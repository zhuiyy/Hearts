"""Generate reproducible example hands and compare all Passing V1 candidates."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter

from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.evaluation.display import format_cards
from hearts.strategies.random import create_strategy

from .memory import CARD_INDEX
from .passing import PassingScore, PassingV1, PassingWeights
from .passing_risk import PassingRiskTable


def _score_row(score: PassingScore, weights: PassingWeights) -> str:
    return (f"| `{format_cards(score.cards)}` | {score.hearts:.3f} | {weights.pig * score.pig:.3f} | "
            f"{score.void:.3f} | {score.anti_moon:.3f} | {score.opening:.3f} | {score.loss:.3f} |")


def run_demo(risk_path: Path, output: Path, count: int = 10, seed: int = 42,
             incoming_samples: int = 512, allocations: int = 64) -> list[dict]:
    if count <= 0:
        raise ValueError("case count must be positive")
    output.mkdir(parents=True, exist_ok=True)
    risk = PassingRiskTable(risk_path)
    weights = PassingWeights()
    passing = PassingV1(risk, weights, incoming_samples, allocations)
    rng = Random(seed)
    rules = RuleSet.standard()
    cases = []
    details = []
    all_candidates = []
    began = perf_counter()
    for case in range(1, count + 1):
        # Cycle through left, right, across, skipping non-passing deals.
        deal_number = case + (case - 1) // 3
        seat = (case - 1) % 4
        deal_seed = rng.getrandbits(64)
        strategy_seeds = tuple(rng.getrandbits(64) for _ in range(4))
        simulation_seed = rng.getrandbits(64)
        players = tuple(Player(PlayerState(i), create_strategy(value)) for i, value in enumerate(strategy_seeds))
        deal = Deal(players, rules, deal_seed, deal_number)
        deal.deal_cards()
        observation = deal.get_observation(seat)
        before = perf_counter()
        scores = passing.evaluate(observation, simulation_seed)
        selected = scores[0]
        baseline_cards = tuple(sorted(observation.hand, key=lambda c: (
            -risk.marginal_penalty[CARD_INDEX[c]], CARD_INDEX[c]),)[:3])
        baseline = next(item for item in scores if set(item.cards) == set(baseline_cards))
        remaining = tuple(card for card in observation.hand if card not in selected.cards)
        entry = {
            "case": case, "seat": seat, "passing_direction": observation.public.pass_direction.value,
            "deal_number": deal_number, "deal_seed": deal_seed, "simulation_seed": simulation_seed,
            "strategy_seeds": strategy_seeds, "original_cards": format_cards(observation.hand),
            "passed_cards": format_cards(selected.cards), "retained_cards": format_cards(remaining),
            "marginal_baseline": format_cards(baseline.cards), "score": selected.loss,
            "baseline_score": baseline.loss, "evaluated_candidates": len(scores),
        }
        cases.append(entry)
        for rank, score in enumerate(scores, start=1):
            all_candidates.append({"case": case, "rank": rank, "passed_cards": format_cards(score.cards),
                                   "hearts": score.hearts, "pig_probability_score": score.pig,
                                   "pig_points": weights.pig * score.pig, "void_opportunities": score.void,
                                   "anti_moon": score.anti_moon, "opening_relief": score.opening,
                                   "loss": score.loss, "marginal_baseline": score == baseline})
        details.extend((
            f"## Case {case} · Seat {seat} · {entry['passing_direction']}", "",
            f"- 发牌：`{entry['original_cards']}`", f"- V1 换出：**`{entry['passed_cards']}`**",
            f"- 保留：`{entry['retained_cards']}`", f"- 纯单牌风险对照：`{entry['marginal_baseline']}`", "",
            "| 换牌组合 | 红心风险 | 猪风险分 | 缺色机会 | 防射月 | 首墩减免 | 综合分 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            *(_score_row(score, weights) for score in scores[:3]),
            *([_score_row(baseline, weights)] if baseline not in scores[:3] else []), "",
        ))
        print(f"Case {case}: {entry['original_cards']} -> {entry['passed_cards']} | "
              f"J={selected.loss:.3f} ({perf_counter() - before:.1f}s)", flush=True)

    with (output / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_candidates[0]))
        writer.writeheader()
        writer.writerows(all_candidates)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    (output / "config.json").write_text(json.dumps({
        "seed": seed, "cases": count, "incoming_samples": incoming_samples,
        "allocations_per_incoming": allocations, "minimum_risk_samples": risk.min_samples,
        "weights": asdict(weights), "risk_table": str(risk_path.resolve()), "elapsed_seconds": perf_counter() - began,
        "deals": cases,
    }, indent=2), encoding="utf-8")

    overview = ["# Rubis V1 · Passing 预览", "",
                f"随机生成 {count} 组合法换牌手牌，按每组 286 个候选组合的综合评分选择。",
                f"每组候选共用 {incoming_samples} 组可能来牌，每组来牌使用 {allocations} 组未知牌位分配。",
                "当前权重为红心风险 1、猪风险 13、缺色 0.25、防射月 2、首墩减免 1。综合分越低越好。", "",
                "风险估计来自 E01 手牌结构条件表。评分属于普通避分的启发式损失，出现负数表示评价优势。", "",
                "| Case | 原始手牌 | V1 换出 | 单牌风险对照 | 综合分 |",
                "| --- | --- | --- | --- | ---: |"]
    for case in cases:
        overview.append(f"| {case['case']} | `{case['original_cards']}` | **`{case['passed_cards']}`** | "
                        f"`{case['marginal_baseline']}` | {case['score']:.3f} |")
    overview.extend(("", "[所有候选分数](candidates.csv) · [案例数据](cases.csv) · [运行配置](config.json)", ""))
    (output / "report.md").write_text("\n".join(overview + details), encoding="utf-8")
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("risk_table", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--incoming-samples", type=int, default=512)
    parser.add_argument("--allocations", type=int, default=64)
    args = parser.parse_args()
    run_demo(args.risk_table, args.output, args.count, args.seed, args.incoming_samples, args.allocations)
