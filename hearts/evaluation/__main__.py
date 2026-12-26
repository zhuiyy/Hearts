import argparse

from hearts.core.rules import RuleSet
from hearts.strategies import STRATEGY_LABELS, TABLE_FREE_STRATEGIES, V15_TABLE_STRATEGIES, strategy_factory

from .display import DISPLAY_MODES, TerminalDisplay
from .evaluation import Evaluation, EvaluationConfig, EvaluationMode, StrategySpec


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate four independent Hearts strategies.")
    parser.add_argument("--mode", choices=[mode.value for mode in EvaluationMode], default="first_to_100")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ruleset", help="Path to a custom ruleset JSON file")
    parser.add_argument("--output", help="Path for the experiment results JSON")
    parser.add_argument("--save-history", action="store_true", help="Include full game histories in results")
    parser.add_argument("--strategies", nargs=4, choices=(*STRATEGY_LABELS, "rule_based"), default=["random"] * 4,
                        help="Strategy for each of the four rotating slots")
    parser.add_argument("--risk-directory", help="Directory containing the Rubis V1 risk tables")
    parser.add_argument("--v15-risk-directory", help="Rubis V1.5 table directory including provenance.json")
    parser.add_argument(
        "--display", nargs="?", const="all", choices=DISPLAY_MODES,
        help="Stream a game from all seats or a single seat's perspective",
    )
    parser.add_argument("--step", action="store_true", help="Wait for Enter between displayed events")
    args = parser.parse_args()
    if args.step and args.display is None:
        parser.error("--step requires --display")

    rules = RuleSet.load(args.ruleset) if args.ruleset else RuleSet.standard()
    specs = []
    for slot, name in enumerate(args.strategies, 1):
        name = "rubis_v1" if name == "rule_based" else name
        factory = strategy_factory(name)
        parameters = {}
        if name in V15_TABLE_STRATEGIES:
            if args.v15_risk_directory:
                parameters["risk_directory"] = args.v15_risk_directory
        elif args.risk_directory and name not in TABLE_FREE_STRATEGIES:
            parameters["risk_directory"] = args.risk_directory
        specs.append(StrategySpec(f"{STRATEGY_LABELS[name]} {slot}", factory, parameters))
    config = EvaluationConfig(
        EvaluationMode(args.mode), args.count,
        tuple(specs),
        args.seed, rules, args.save_history,
    )
    display = TerminalDisplay(args.display, args.step) if args.display is not None else None
    result = Evaluation(config).run(display)
    for strategy in result.statistics:
        performance = strategy.performance
        print(f"{strategy.name}: mean score={performance.mean_score:.2f}, mean rank={performance.mean_rank:.2f}", end="")
        if performance.win_rate is not None:
            print(f", win rate={performance.win_rate:.2%}")
        else:
            print(f", aggregate rank={strategy.fixed_deals_rank}")
    if args.output:
        result.export_json(args.output)


if __name__ == "__main__":
    main()
