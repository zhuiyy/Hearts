"""Replay both paired panels, then compare Rubis V1.5, V1 and Win7."""

import argparse
import gzip
import json
from pathlib import Path
from random import Random

import numpy as np

from hearts.evaluation.experiments.archive import matches_snapshot
from hearts.evaluation.experiments.e05 import analysis as audit, collect as e05
from .vs_win7 import FIXED, ROOT, SEED, configuration, filename

HERE = Path(__file__).parent
HAND = ("raw", "score", "hearts", "queen", "moon", "q_self", "q_over", "q_discard")
GAME = ("win", "rank", "final")
LABELS = {"WRRR": "3 家 R", "WWRR": "2 家 R 相邻", "WRWR": "2 家 R 对坐",
          "RWWW": "1 家 R", "balanced": "**四组等权**"}


def validate_config(root, baseline, blocks):
    if blocks < 1:
        raise ValueError("need at least one block")
    new, old = [json.loads((p / "config.json").read_text(encoding="utf-8")) for p in (root, baseline)]
    if not matches_snapshot(new, json.loads(json.dumps(configuration()))):
        raise ValueError("experiment differs from the current policy or environment")
    if old["blocks"] < blocks or any(old[k] != new[k] for k in ("fixed", "seed", "layouts", "rules", "win7")):
        raise ValueError("unmatched baseline")
    if (old["rubis"] != e05.PARAMETERS
            or any(new["sha256"].get(k) != v for k, v in old["sha256"].items())):
        raise ValueError("E05 parameters or files changed")


def matches(root, block, current):
    if not current:
        data = audit.read_block(root, block)
        if data["game_seed"] != e05.stream_seed(SEED, block, "deck") or data["block"] != block:
            raise ValueError("wrong E05 block")
        return data["matches"]
    rows = []
    for layout in e05.LAYOUTS:
        for rot in range(4):
            with gzip.open(filename(root, block, layout, rot), "rt", encoding="utf-8") as f:
                m = json.load(f)
            if (m["block"], m["layout"], m["rotation"]) != (block, layout, rot):
                raise ValueError("wrong match file")
            rows.append(m)
    return rows


def panel(root, blocks, current):
    # Each observation is one side's per-seat mean, in R, W order.
    hands = np.empty((4, blocks, FIXED, 4, 2, len(HAND)))
    games = np.empty((4, blocks, 4, 2, len(GAME)))
    checked = ties = 0
    seen = set()
    for b in range(1, blocks+1):
        rows = matches(root, b, current)
        expected = {(layout, rot) for layout in e05.LAYOUTS for rot in range(4)}
        if len(rows) != len(expected) or {(m["layout"], m["rotation"]) for m in rows} != expected:
            raise ValueError("incomplete layout or rotation")
        rng = Random(e05.stream_seed(SEED, b, "deck"))
        decks = [rng.getrandbits(64) for _ in range(max(len(m["deals"]) for m in rows))]
        if seen.intersection(decks) or len(set(decks)) != len(decks):
            raise ValueError("duplicate deck")
        seen.update(decks)
        for m in rows:
            layout, rot = m["layout"], m["rotation"]
            order = e05.seats(layout, rot)
            if m["seats"] != order:
                raise ValueError("wrong seat order")
            audit.validate_match(m, decks, FIXED)
            ties += len(m["winners"]) > 1
            idx = e05.LAYOUTS.index(layout)
            sides = [[i for i, s in enumerate(order) if s == k] for k in "RW"]
            for k, seats in enumerate(sides):
                games[idx, b-1, rot, k] = np.mean([
                    [i in m["winners"], m["ranks"][i], m["scores"][i]] for i in seats], axis=0)
            for j, deal in enumerate(m["deals"]):
                audit.replay(deal)
                checked += 1
                if j >= FIXED:
                    continue
                stats = audit.features(deal)
                for s in stats:
                    s["raw"] = s["hearts"] + 13*s["queen"]
                for k, seats in enumerate(sides):
                    hands[idx, b-1, j, rot, k] = np.mean(
                        [[stats[i][field] for field in HAND] for i in seats], axis=0)
    return hands.mean(axis=3).reshape(4, -1, 2, len(HAND)), games.mean(axis=2), checked, ties


def summary(old, new):
    result = {}
    for index, layout in enumerate(LABELS):
        def select(values):
            return values.mean(axis=0) if layout == "balanced" else values[index]

        h0, g0, h, g = map(select, (*old[:2], *new[:2]))
        strata = np.arange(len(h)) % 4

        def means(a, b):
            return {**dict(zip(HAND, a.mean(axis=0).tolist())),
                    **dict(zip(GAME, b.mean(axis=0).tolist()))}

        def compare(a):
            return {field: audit.estimate(col, strata) for field, col in zip(HAND, a.T)}

        result[layout] = dict(
            v15=means(h[:, 0], g[:, 0]), win7=means(h[:, 1], g[:, 1]),
            v1=means(h0[:, 0], g0[:, 0]), win7_old=means(h0[:, 1], g0[:, 1]),
            gap=compare(h[:, 1]-h[:, 0]), old_gap=compare(h0[:, 1]-h0[:, 0]),
            change=compare(h[:, 0]-h0[:, 0]),
            gap_change=compare((h[:, 1]-h[:, 0])-(h0[:, 1]-h0[:, 0])),
            win_gap=audit.estimate(g[:, 1, 0]-g[:, 0, 0]) if len(g) > 1 else None)
    return result


def interval(stat):
    if stat["ci"] is None:
        return f'{stat["mean"]:+.3f}'
    lo, hi = stat["ci"]
    return f'{stat["mean"]:+.3f} [{lo:+.3f}, {hi:+.3f}]'


def render(data):
    blocks = data["blocks"]
    results = data["layouts"]
    avg = results["balanced"]
    r, w = avg["v15"], avg["win7"]
    lines = [
        "# Rubis V1.5 与 Win7 配对对战", "",
        f"四种阵容等权，每座每副平均原始罚分为 V1.5 **{r['raw']:.3f}**、Win7 **{w['raw']:.3f}**。"
        f"射月结算后为 **{r['score']:.3f}** 和 **{w['score']:.3f}**。"
        f"原始分差为 {interval(avg['gap']['raw'])}，结算分差为 {interval(avg['gap']['score'])}。", "",
        f"Win7 的每座射月率为 {w['moon']:.2%}，V1.5 为 {r['moon']:.2%}。"
        f"射月修正让 Win7 相对多减了 {52*(w['moon']-r['moon']):.3f} 分。"
        + ("结算分差的区间包含零，这批牌还不足以确定哪家结算表现更好。"
           if avg["gap"]["score"]["ci"] and avg["gap"]["score"]["ci"][0] <= 0 <= avg["gap"]["score"]["ci"][1]
           else ""), "",
        f"R 代表 V1.5，W 代表 Win7，四人各自避分。共 {16*blocks} 场，每组 {4*blocks} 场。"
        f"固定样本共 {16*blocks*FIXED} 副次，来自 {blocks*FIXED} 副不同的发牌。"
        "分数和名次越低越好。分差为 W 减 R，正值表示 R 占优。方括号内为逐项近似 95% 置信区间。", "",
        "## 单副避分", "",
        "| 阵容 | R 原始 | W 原始 | 原始分差 | R 结算 | W 结算 | 结算分差 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, name in LABELS.items():
        t = results[key]
        r, w = t["v15"], t["win7"]
        lines.append(f"| {name} | {r['raw']:.3f} | {w['raw']:.3f} | {interval(t['gap']['raw'])} | "
                     f"{r['score']:.3f} | {w['score']:.3f} | {interval(t['gap']['score'])} |")
    lines += ["", "## 分牌来源", "",
              "下列各对数值按 R / W 排列。原始罚分为红桃张数加 13 倍吃猪次数。射月者由 26 分改记 −26 分。", "",
              "| 阵容 | 平均红桃 | 吃猪率 | 射月率 |",
              "| --- | ---: | ---: | ---: |"]
    for key, name in LABELS.items():
        r, w = results[key]["v15"], results[key]["win7"]
        lines.append(f"| {name} | {r['hearts']:.3f} / {w['hearts']:.3f} | "
                     f"{r['queen']:.2%} / {w['queen']:.2%} | {r['moon']:.2%} / {w['moon']:.2%} |")
    lines += ["", "## 百分制整场", "",
              f"每座单独统计，任一座位达到 100 分时结束。{data['ties']} 场并列第一，并列者各记一胜。"
              f"同组四次轮换共享牌序，仅有 {blocks} 组独立牌序，胜率只作描述。", "",
              "| 阵容 | R 胜率 | W 胜率 | R / W 平均名次 | R / W 终局均分 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for key, name in LABELS.items():
        r, w = results[key]["v15"], results[key]["win7"]
        lines.append(f"| {name} | {r['win']:.2%} | {w['win']:.2%} | "
                     f"{r['rank']:.2f} / {w['rank']:.2f} | {r['final']:.2f} / {w['final']:.2f} |")
    lines += ["", "## 和同牌 V1 对照", "",
              f"使用 [E05](../../evaluation/experiments/E05.md) 的前 {blocks} 组牌序。每桌所有 R 同时替换，"
              "Win7 会根据新局面改变行动。前两列分差仍用 W 减 R，后两列只看 Rubis 自身，新减旧为负表示改善。", "",
              "| 阵容 | V1 时结算分差 | V1.5 时结算分差 | R 原始分变化 | R 结算分变化 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for key, name in LABELS.items():
        t = results[key]
        lines.append(f"| {name} | {t['old_gap']['score']['mean']:+.3f} | {t['gap']['score']['mean']:+.3f} | "
                     f"{interval(t['change']['raw'])} | {interval(t['change']['score'])} |")
    c = avg["change"]
    lines += ["", f"四组等权，Rubis 每座每副的红桃变化为 {c['hearts']['mean']:+.3f} 张，"
              f"吃猪率变化为 {100*c['queen']['mean']:+.2f} 个百分点，"
              f"射月率变化为 {100*c['moon']['mean']:+.2f} 个百分点。"
              f"相对 Win7 的结算分差变化为 {interval(avg['gap_change']['score'])}，正值表示改善。", "",
              "作为背景，完整 E05 的 60 组牌序中，Win7 平均比 V1 少拿 0.35 分。"
              "上表只比较双方都跑过的牌序，不能把这次结果直接减去历史总体均值。", "",
              "### Rubis 在什么情况下吃到黑桃 Q", "",
              "下表每项均按每座每副计算，三类互斥，合计为吃猪率。自己用 ♠Q 赢指黑桃领出且 ♠Q 最大。"
              "用大黑桃赢指用 ♠K 或 ♠A 收到 ♠Q。被垫指非黑桃领出、另一家垫出 ♠Q。", "",
              "| 四组等权 | 自己用 ♠Q 赢 | 用大黑桃赢 | 被垫 ♠Q | 合计 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for key, version in (("v1", "V1"), ("v15", "V1.5")):
        s = avg[key]
        lines.append(f"| {version} | {s['q_self']:.2%} | {s['q_over']:.2%} | "
                     f"{s['q_discard']:.2%} | {s['queen']:.2%} |")
    lo, hi = c["queen"]["ci"] or (None, None)
    if lo is not None:
        lines += ["", f"吃猪率变化的配对 95% 区间为 [{100*lo:+.2f}, {100*hi:+.2f}] 个百分点。"
                  "这里同时查看了多项指标，区间未做多重比较校正。"]
    lines += ["",
              "## 复核方法", "",
              f"- 种子 {SEED}，每场固定取前 {FIXED} 副。提前结束后补齐的牌仅进单副统计，超出的牌仅进整场统计。",
              "- 先在每副内按策略平均各座，再平均四次轮换。汇总在同一副内对四组等权，"
              "最后按换牌方向分层，对独立发牌的配对差使用 E05 的 t 区间。多项比较仅用于探索。",
              "- V1.5 每次取 256 种分配，模拟其中 16 个样本的本墩后手，模拟对手仍为冻结 V1。"
              "换牌抽样 128 组，每组 64 种分配。",
              f"- 已逐副重放 V1.5 场次的 {data['checked']} 条记录与 V1 场次的 {data['old_checked']} 条记录，"
              "核验发牌、传牌、行动合法性、赢家、结算和终局排名。"
              "详见[策略说明](README.md)与[射月复盘](../../../Research/Experiments/2026-12-25-win7-moon.md)。", ""]
    return "\n".join(lines)


def run(root, baseline, blocks, output):
    validate_config(root, baseline, blocks)
    old = panel(baseline, blocks, False)
    new = panel(root, blocks, True)
    data = dict(seed=SEED, blocks=blocks, fixed=FIXED, checked=new[2], old_checked=old[2],
                ties=new[3], layouts=summary(old, new))
    (output / "assets").mkdir(exist_ok=True, parents=True)
    (output / "assets/win7_summary.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    (output / "win7_report.md").write_text(render(data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, default=e05.ROOT)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    run(args.input, args.baseline, args.blocks, args.output)
