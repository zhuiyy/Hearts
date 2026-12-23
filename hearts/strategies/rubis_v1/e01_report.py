"""Aggregate E01 observations and render a standalone research report."""

import csv
import html
import json
from math import sqrt
from pathlib import Path

import numpy as np

from hearts.evaluation.display import format_card

from .e01 import PRIOR_NAMES, validate_records
from .memory import CARDS


HISTOGRAM_SHAPE = (52, 13, 3, 3, 11)
METRICS = (
    "plays", "wins", "p_win", "mean_hearts_given_win", "p_pig_given_win",
    "p_safe_given_win", "p_safe_win", "expected_hearts", "p_catch_pig", "expected_penalty",
    "p_win_ci95_low", "p_win_ci95_high", "mean_hearts_given_win_se",
    "p_pig_given_win_ci95_low", "p_pig_given_win_ci95_high",
)
JOINT_COLUMNS = tuple(f"wins_h{hearts}_q{pig}" for hearts in range(5) for pig in range(2))


def outcome_bins(rows: np.ndarray) -> np.ndarray:
    return np.where(rows["won"], 1 + 2 * rows["hearts"] + rows["pig"], 0).astype(np.int64)


def _wilson_interval(successes: int, samples: int) -> tuple[float | None, float | None]:
    if samples == 0:
        return None, None
    z = 1.959963984540054
    p = successes / samples
    adjustment = z * z / samples
    center = (p + adjustment / 2) / (1 + adjustment)
    radius = z * sqrt(p * (1 - p) / samples + adjustment / (4 * samples)) / (1 + adjustment)
    return max(0.0, center - radius), min(1.0, center + radius)


def metrics(histogram: np.ndarray) -> dict:
    total = int(histogram.sum())
    joint = histogram[1:].reshape(5, 2)
    wins = int(joint.sum())
    hearts = int(np.dot(joint.sum(axis=1), np.arange(5)))
    pigs = int(joint[:, 1].sum())
    safe = int(joint[0, 0])
    win_low, win_high = _wilson_interval(wins, total)
    pig_low, pig_high = _wilson_interval(pigs, wins)
    hearts_se = None
    if wins > 1:
        squared_hearts = int(np.dot(joint.sum(axis=1), np.arange(5) ** 2))
        variance = max(0.0, (squared_hearts - hearts * hearts / wins) / (wins - 1))
        hearts_se = sqrt(variance / wins)
    return {
        "plays": total,
        "wins": wins,
        "p_win": wins / total if total else None,
        "mean_hearts_given_win": hearts / wins if wins else None,
        "p_pig_given_win": pigs / wins if wins else None,
        "p_safe_given_win": safe / wins if wins else None,
        "p_safe_win": safe / total if total else None,
        "expected_hearts": hearts / total if total else None,
        "p_catch_pig": pigs / total if total else None,
        "expected_penalty": (hearts + 13 * pigs) / total if total else None,
        "p_win_ci95_low": win_low,
        "p_win_ci95_high": win_high,
        "mean_hearts_given_win_se": hearts_se,
        "p_pig_given_win_ci95_low": pig_low,
        "p_pig_given_win_ci95_high": pig_high,
        **{name: int(value) for name, value in zip(JOINT_COLUMNS, histogram[1:], strict=True)},
    }


def aggregate(output: Path, manifest: dict) -> np.ndarray:
    counts = np.zeros(int(np.prod(HISTOGRAM_SHAPE)), dtype=np.int64)
    for chunk in manifest["chunks"]:
        with np.load(output / chunk["path"], allow_pickle=False) as archive:
            rows = archive["records"]
        validate_records(rows, chunk["deals"])
        keys = np.ravel_multi_index((
            rows["card"], rows["trick"] - 1, rows["win_prior"], rows["pig_prior"], outcome_bins(rows),
        ), HISTOGRAM_SHAPE)
        counts += np.bincount(keys, minlength=len(counts))
    return counts.reshape(HISTOGRAM_SHAPE)


def _write_csv(path: Path, labels: tuple[str, ...], entries) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=(*labels, *METRICS, *JOINT_COLUMNS))
        writer.writeheader()
        for label_values, histogram in entries:
            writer.writerow({**dict(zip(labels, label_values, strict=True)), **metrics(histogram)})


def _convergence(output: Path, directory: Path, deals: int) -> list[dict]:
    checkpoints = sorted(path for path in output.glob("summary_*")
                         if path.is_dir() and path.name[8:].isdigit() and int(path.name[8:]) <= deals)
    results = []
    previous = None
    previous_size = None
    for checkpoint in checkpoints:
        with np.load(checkpoint / "conditional_histograms.npz", allow_pickle=False) as archive:
            current = [metrics(row) for row in archive["counts"].sum(axis=(1, 2, 3))]
        size = int(checkpoint.name[8:])
        if previous is not None:
            for metric in ("p_win", "mean_hearts_given_win", "p_pig_given_win", "p_safe_given_win", "expected_penalty"):
                differences = [(abs(now[metric] - old[metric]), index)
                               for index, (old, now) in enumerate(zip(previous, current, strict=True))
                               if old[metric] is not None and now[metric] is not None]
                maximum, card_index = max(differences)
                results.append({
                    "from_deals": previous_size, "to_deals": size, "metric": metric,
                    "comparable_cards": len(differences),
                    "mean_absolute_change": sum(change for change, _ in differences) / len(differences),
                    "max_absolute_change": maximum, "max_change_card": format_card(CARDS[card_index]),
                })
        previous, previous_size = current, size

    columns = ("from_deals", "to_deals", "metric", "comparable_cards", "mean_absolute_change",
               "max_absolute_change", "max_change_card")
    with (directory / "convergence.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    return results


def _display(value: float | None, percentage: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:.1%}" if percentage else f"{value:.3f}"


def _heatmap(counts: np.ndarray, key: str, title: str, limit: float, percentage: bool) -> str:
    lines = [f"<h2>{html.escape(title)}</h2><div class='scroll'><table class='heatmap'><thead>"
             "<tr><th>Card</th>" + "".join(f"<th>{trick}</th>" for trick in range(1, 14)) + "</tr></thead><tbody>"]
    for card_index, card in enumerate(CARDS):
        cells = [f"<tr><th>{format_card(card)}</th>"]
        for trick in range(13):
            result = metrics(counts[card_index, trick])
            value = result[key]
            label = _display(value, percentage)
            opacity = 0 if value is None else min(1.0, value / limit)
            background = "#e9ecee" if value is None else f"rgba(19,100,122,{0.07 + opacity * 0.86:.2f})"
            color = "white" if opacity > 0.58 else "#172a31"
            tooltip = f"{format_card(card)} · Trick {trick + 1} · N={result['plays']:,} · Wins={result['wins']:,}"
            cells.append(f"<td style='background:{background};color:{color}' title='{tooltip}'>{label}</td>")
        lines.append("".join(cells) + "</tr>")
    return "\n".join(lines) + "</tbody></table></div>"


def render_report(directory: Path, counts: np.ndarray, manifest: dict, config: dict, convergence: list[dict]) -> None:
    by_card_trick = counts.sum(axis=(2, 3))
    by_card = by_card_trick.sum(axis=1)
    overall = metrics(by_card.sum(axis=0))
    rows = []
    for card, histogram in zip(CARDS, by_card, strict=True):
        item = metrics(histogram)
        values = [format_card(card), f"{item['plays']:,}", f"{item['wins']:,}",
                  _display(item["p_win"], True), _display(item["mean_hearts_given_win"]),
                  _display(item["p_pig_given_win"], True), _display(item["p_safe_given_win"], True),
                  _display(item["expected_penalty"])]
        rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>")

    captures = by_card[:, 1:].reshape(52, 5, 2)[:, :, 1].sum(axis=1)
    order = np.argsort(-captures, kind="stable")
    pig_rows = "".join(f"<tr><th>{format_card(CARDS[index])}</th><td>{captures[index]:,}</td>"
                       f"<td>{captures[index] / manifest['deals']:.2%}</td></tr>" for index in order)
    convergence_rows = "".join(f"<tr><th>{item['from_deals']:,} → {item['to_deals']:,}</th>"
                               f"<td>{item['metric']}</td><td>{item['comparable_cards']}</td>"
                               f"<td>{item['mean_absolute_change']:.5f}</td>"
                               f"<td>{item['max_absolute_change']:.5f}</td><td>{item['max_change_card']}</td></tr>"
                               for item in convergence)
    multiplicity_section = ""
    multiplicity_path = directory / "location_multiplicity.json"
    if multiplicity_path.exists():
        multiplicity = json.loads(multiplicity_path.read_text(encoding="utf-8"))
        if multiplicity["samples"] == manifest["plays"]:
            state_rows = []
            for key, label in (("X", "完整 52 维 X"), ("C_X", "具体牌 C 与完整 X")):
                item = multiplicity[key]
                state_rows.append(f"<tr><th>{label}</th><td>{item['distinct']:,}</td>"
                                  f"<td>{item['mean_samples_per_distinct']:.6f}</td>"
                                  f"<td>{item['maximum_samples_per_distinct']:,}</td>"
                                  f"<td>{item['singleton_sample_share']:.2%}</td></tr>")
            multiplicity_section = ("<h2>完整条件的样本重复情况</h2><table><thead><tr><th>条件</th><th>不同条件数</th>"
                                    "<th>平均样本数</th><th>最大样本数</th><th>唯一状态样本占比</th>"
                                    f"</tr></thead><tbody>{''.join(state_rows)}</tbody></table>"
                                    "<p class='note'>采用无损编码与精确排序统计。"
                                    "<a href='location_multiplicity.csv'>重复次数分布</a> · "
                                    "<a href='location_multiplicity_by_ordinal.csv'>出牌序号统计</a></p>")
    split_section = ""
    split_path = directory / "split_stability.json"
    if split_path.exists():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        if 2 * split["deals_per_half"] == manifest["deals"]:
            split_rows = "".join(f"<tr><th>{item['view']}</th><td>{item['metric']}</td>"
                                 f"<td>{item['compared_groups']:,}</td><td>{item['mean_absolute_difference']:.6f}</td>"
                                 f"<td>{item['max_absolute_difference']:.6f}</td></tr>"
                                 for item in split["comparisons"])
            split_section = (f"<h2>两个独立子样本的稳定性比较</h2><p>每半组 {split['deals_per_half']:,} 次 Deal，"
                             "对应条件在每半组中至少有 1,000 次有效记录。"
                             "<a href='split_stability.csv'>概要数据</a> · <a href='split_stability_by_card.csv'>逐牌数据</a></p>"
                             "<div class='scroll'><table><thead><tr><th>分组</th><th>指标</th><th>有效组数</th>"
                             f"<th>平均绝对差异</th><th>最大绝对差异</th></tr></thead><tbody>{split_rows}</tbody></table></div>")

    report = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>E01 Random risk estimates</title>
<style>
body{{font:15px/1.6 system-ui,sans-serif;color:#172a31;margin:0;background:#f3f5f5}}
main{{max-width:1200px;margin:auto;padding:28px}}h1{{margin:0;color:#124550}}h2{{margin-top:36px}}
table{{border-collapse:collapse;background:white;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:6px 9px;text-align:right;border:1px solid #dce2e3}}th{{background:#edf2f2;color:#314d57}}
th:first-child,td:first-child{{text-align:left}}.scroll{{overflow:auto}}.heatmap{{min-width:800px}}
.heatmap td{{text-align:center;font-size:12px}}.heatmap th:first-child{{position:sticky;left:0}}
.summary{{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}}.metric{{background:white;border:1px solid #dce2e3;padding:12px 18px}}
.metric strong{{display:block;font-size:23px}}a{{color:#14647a}}.note{{color:#48616a}}
</style><main>
<h1>E01 · Random 对局出牌风险估计</h1>
<p>四个独立 Random Strategy。默认 Hearts 规则。实验种子 {config['seed']}。</p>
<div class="summary"><div class="metric">Deal<strong>{manifest['deals']:,}</strong></div>
<div class="metric">出牌记录<strong>{manifest['plays']:,}</strong></div>
<div class="metric">赢墩记录<strong>{overall['wins']:,}</strong></div>
<div class="metric">原始平均罚分/出牌<strong>{overall['expected_penalty']:.3f}</strong></div></div>
<p>每次出牌先记录完整 52 维 CardLocation，然后使用整墩的红心数和 SQ 是否出现作为结果标签。
表格和图展示高维条件的低维投影。所有条件计数均基于 Random 的合法行动分布。灰色代表条件下没有有效样本。</p>
<p><a href="card_estimates.csv">逐牌统计</a> · <a href="card_trick_estimates.csv">逐牌与墩序号统计</a> ·
<a href="conditional_estimates.csv">规则先验条件统计</a> · <a href="pig_captures.csv">SQ 捕获分布</a> ·
<a href="convergence.csv">阶段稳定性</a></p>
{multiplicity_section}
<h2>逐牌风险</h2><div class="scroll"><table><thead><tr><th>Card</th><th>N</th><th>Wins</th><th>P(win)</th>
<th>E(H | win)</th><th>P(SQ | win)</th><th>P(safe | win)</th><th>E(penalty)</th></tr></thead><tbody>
{''.join(rows)}</tbody></table></div>
<p class="note">E(H | win) 为整个 Trick 的红心数量，P(SQ | win) 为赢墩后捕获 SQ 的条件概率。CSV 附带经验比例的 95% Wilson 区间及条件均值标准误。</p>
<h2>样本量增加后的估计稳定性</h2><table><thead><tr><th>Deal 数</th><th>指标</th><th>有效牌数</th>
<th>平均绝对变化</th><th>最大绝对变化</th><th>最大变化牌</th></tr></thead><tbody>{convergence_rows}</tbody></table>
{split_section}
{_heatmap(by_card_trick, 'p_win', '赢墩概率 · P(win | card, trick)', 1.0, True)}
{_heatmap(by_card_trick, 'mean_hearts_given_win', '赢墩条件下红心数量 · E(H | win, card, trick)', 4.0, False)}
{_heatmap(by_card_trick, 'p_pig_given_win', '赢墩条件下吃猪概率 · P(SQ | win, card, trick)', 1.0, True)}
{_heatmap(by_card_trick, 'p_safe_given_win', '安全赢墩 · P(H=0, SQ absent | win, card, trick)', 1.0, True)}
<h2>捕获 SQ 的胜牌</h2><table><thead><tr><th>Card</th><th>次数</th><th>占全部 SQ 捕获的比例</th></tr></thead>
<tbody>{pig_rows}</tbody></table>
<p class="note">全部条件估计和样本数见 CSV。原始高维数据位于实验目录的 data 子目录，可通过 E01 query 工具按 CardLocation 的一个或多个坐标查询。</p>
</main></html>"""
    (directory / "report.html").write_text(report, encoding="utf-8")


def summarize(output: Path, manifest: dict) -> Path:
    counts = aggregate(output, manifest)
    if counts.sum() != manifest["plays"]:
        raise RuntimeError("manifest and aggregate play counts differ")
    directory = output / f"summary_{manifest['deals']:09d}"
    directory.mkdir(exist_ok=True)
    (directory / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    by_card_trick = counts.sum(axis=(2, 3))
    by_card = by_card_trick.sum(axis=1)

    _write_csv(directory / "card_estimates.csv", ("card",),
               (((format_card(card),), by_card[index]) for index, card in enumerate(CARDS)))
    _write_csv(directory / "card_trick_estimates.csv", ("card", "trick"),
               (((format_card(card), trick + 1), by_card_trick[index, trick])
                for index, card in enumerate(CARDS) for trick in range(13)))
    _write_csv(directory / "conditional_estimates.csv", ("card", "trick", "win_prior", "pig_prior"),
               (((format_card(card), trick + 1, PRIOR_NAMES[win], PRIOR_NAMES[pig]), counts[index, trick, win, pig])
                for index, card in enumerate(CARDS) for trick in range(13)
                for win in range(3) for pig in range(3)))

    captures = by_card[:, 1:].reshape(52, 5, 2)[:, :, 1].sum(axis=1)
    with (directory / "pig_captures.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("winning_card", "captures", "share"))
        for card, count in zip(CARDS, captures, strict=True):
            writer.writerow((format_card(card), int(count), int(count) / manifest["deals"]))

    overall = metrics(by_card.sum(axis=0))
    # Plays within a Deal are dependent, and the complete-Deal totals have fixed identities.
    for key in ("p_win_ci95_low", "p_win_ci95_high", "mean_hearts_given_win_se",
                "p_pig_given_win_ci95_low", "p_pig_given_win_ci95_high"):
        overall[key] = None
    statistics = {
        "deals": manifest["deals"],
        "plays": manifest["plays"],
        "overall": overall,
        "win_prior_counts": dict(zip(PRIOR_NAMES, counts.sum(axis=(0, 1, 3, 4)).tolist(), strict=True)),
        "pig_prior_counts": dict(zip(PRIOR_NAMES, counts.sum(axis=(0, 1, 2, 4)).tolist(), strict=True)),
        "occupied_condition_cells": int(np.count_nonzero(counts.sum(axis=-1))),
        "total_condition_cells": int(np.prod(HISTOGRAM_SHAPE[:-1])),
    }
    (directory / "summary.json").write_text(json.dumps(statistics, indent=2), encoding="utf-8")
    np.savez_compressed(directory / "conditional_histograms.npz", counts=counts)
    convergence = _convergence(output, directory, manifest["deals"])
    render_report(directory, counts, manifest, json.loads((output / "config.json").read_text(encoding="utf-8")), convergence)
    return directory
