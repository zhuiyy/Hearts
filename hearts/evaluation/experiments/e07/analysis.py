"""Cumulative E07 summaries. The sampling unit is an independent deal."""

from collections import defaultdict
from itertools import combinations, permutations
from math import sqrt
from statistics import fmean, stdev

from hearts.core.results import rank_scores
from hearts.strategies import STRATEGY_LABELS

from .schedule import AGENTS


CODES = dict(zip(AGENTS, "WRVBDAMSG", strict=True))


def estimate(values):
    avg = fmean(values)
    half = 1.96 * stdev(values) / sqrt(len(values)) if len(values) >= 8 else None
    return dict(n=len(values), mean=avg,
                ci=[avg - half, avg + half] if half is not None else None)


def summarize(rows):
    by_agent = defaultdict(list)
    pairs = defaultdict(list)
    groups = defaultdict(list)
    for job, result in rows:
        groups[job.deck].append((job, result))
    for group in groups.values():
        if len(group) != 4 or {job.rotation for job, _ in group} != set(range(4)):
            raise ValueError("need four complete rotations")
        table = defaultdict(list)
        for job, result in group:
            scores = result.score_deltas
            ranks = rank_scores(scores)
            moon = result.moon_shooter
            for seat, name in enumerate(job.names):
                score = scores[seat]
                table[name].append((score, (sum(scores) - 4 * score) / 3, ranks[seat],
                                    seat == moon, moon is not None and seat != moon))
        means = {}
        for name, samples in table.items():
            if len(samples) != 4:
                raise ValueError("inconsistent table")
            data = tuple(map(fmean, zip(*samples)))
            by_agent[name].append(data)
            means[name] = data[0]
        for a, b in permutations(table, 2):
            pairs[a, b].append(means[b] - means[a])
    stats = {}
    for name, samples in by_agent.items():
        cols = list(zip(*samples))
        stats[name] = dict(score=estimate(cols[0]), payoff=estimate(cols[1]),
                           rank=fmean(cols[2]), moon=fmean(cols[3]), other=fmean(cols[4]))
    order = sorted(stats, key=lambda a: (-stats[a]["payoff"]["mean"], a))
    matrix = {a: {b: estimate(pairs[a, b]) for b in order if (a, b) in pairs} for a in order}
    return dict(decks=len(groups), trials=len(rows), order=order, agents=stats, matrix=matrix)


def interval(data):
    if not data["ci"]:
        return "—"
    low, high = data["ci"]
    return f"[{low:.2f}, {high:.2f}]"


def report(summary, stage, previous, progress, pilot):
    order = summary["order"]
    matrix = summary["matrix"]
    title = "试跑，禁止用于排名" if pilot else "九进四初筛"
    lines = [
        f"# E07 · {title} · 第 {stage}/4 段累计",
        "",
        f'{summary["decks"]:,} 副独立发牌，{summary["trials"]:,} 次对局。'
        f'实测 {progress["rate"]:.0f} 次/小时，预计剩余 {progress["hours_left"]:.2f} 小时。',
        "",
        "按相对收益从高到低排列。变化为较上段累计名次上升的位数。"
        "结算分越低越好，射月按实际结算选择计分。被射月率为同桌其他人射月的对局占比。",
        "",
        "| 名次 | 策略 | 变化 | 平均结算分 | 95% 区间 | 相对收益 | 95% 区间 | 平均名次 | 射月 | 被射月 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(order):
        stats = summary["agents"][name]
        change = f"{previous.index(name) - i:+d}" if name in previous else "—"
        lines.append(
            f'| {i+1} | {CODES[name]} · {STRATEGY_LABELS[name]} | {change} | '
            f'{stats["score"]["mean"]:.3f} | {interval(stats["score"])} | '
            f'{stats["payoff"]["mean"]:+.3f} | {interval(stats["payoff"])} | '
            f'{stats["rank"]:.3f} | {stats["moon"]:.2%} | {stats["other"]:.2%} |'
        )
    lines.extend(["", "## 同桌结算分差", "",
                  "列策略结算分减行策略结算分，正值代表行策略占优。", "",
                  "| 行 / 列 | " + " | ".join(CODES[a] for a in order) + " |",
                  "|---|" + "---:|" * len(order)])
    for a in order:
        cells = [f'{matrix[a][b]["mean"]:+.2f}' if b in matrix[a] else "—" for b in order]
        lines.append(f"| {CODES[a]} | " + " | ".join(cells) + " |")
    if not pilot:
        lines.extend(["", "## 值得复核的同桌差异", ""])
        edges = []
        for a, b in combinations(order, 2):
            if matrix[a][b]["mean"] < 0:
                a, b = b, a
            edges.append((matrix[a][b]["mean"], a, b))
        for diff, a, b in sorted(edges, reverse=True)[:3]:
            item = matrix[a][b]
            lines.append(f'- {STRATEGY_LABELS[a]} 对 {STRATEGY_LABELS[b]} 平均少得 '
                         f'{diff:.3f} 分，95% 区间 {interval(item)}，共 {item["n"]} 副。')
        lines.extend(["", "同桌差异取绝对值最大的三对。每副先合并四次轮座，"
                      "再按独立发牌计算近似 95% 区间。未校正多重比较和分段查看。"
                      "同桌差异受另两家影响，不能据此判定因果克制或淘汰策略。"])
    return "\n".join(lines)
