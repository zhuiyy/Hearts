import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from hearts.core.rules import PassDirection
from hearts.evaluation import Evaluation, EvaluationConfig, EvaluationMode, StrategySpec
from hearts.strategies.random import create_strategy


class EvaluationTests(TestCase):
    def config(self, mode, count, save_history=True):
        return EvaluationConfig(
            mode, count, tuple(StrategySpec(f"random-{slot}", create_strategy) for slot in range(4)),
            seed=314, save_history=save_history,
        )

    def test_fixed_deals_reproducibility_rotation_and_statistics(self):
        config = self.config(EvaluationMode.FIXED_DEALS, 16)
        result = Evaluation(config).run()
        self.assertEqual(result, Evaluation(config).run())
        self.assertEqual(len(result.trials), 16)
        self.assertEqual(len(result.histories), 16)
        self.assertEqual([trial.fixed_deal_number for trial in result.trials],
                         [number for number in range(1, 5) for _ in range(4)])
        self.assertEqual([history.deals[0].public.pass_direction for history in result.histories],
                         [direction for direction in PassDirection for _ in range(4)])
        for start in range(0, 16, 4):
            block = result.trials[start:start + 4]
            self.assertEqual(len({trial.game_seed for trial in block}), 1)
            self.assertEqual(len({trial.deal_seeds for trial in block}), 1)
            for slot in range(4):
                seats = [trial.strategy_slots_by_seat.index(slot) for trial in block]
                self.assertEqual(set(seats), set(range(4)))
                self.assertEqual(len({trial.strategy_seeds_by_seat[seat]
                                      for trial, seat in zip(block, seats)}), 1)

        for stats in result.statistics:
            scores = [trial.scores[trial.strategy_slots_by_seat.index(stats.slot)] for trial in result.trials]
            self.assertEqual(stats.performance.total_score, sum(scores))
            self.assertEqual(stats.performance.mean_score, sum(scores) / 16)
            self.assertEqual(stats.performance.appearances, 16)
            self.assertIsNone(stats.performance.win_rate)
            self.assertEqual(stats.fixed_deals_rank,
                             1 + sum(other.performance.total_score < stats.performance.total_score
                                     for other in result.statistics))
            self.assertEqual(tuple(seat.performance.appearances for seat in stats.by_seat), (4,) * 4)

    def test_genuine_games_match_scores_rankings_and_win_rates(self):
        config = self.config(EvaluationMode.FIRST_TO_100, 8)
        result = Evaluation(config).run()
        self.assertEqual(result, Evaluation(config).run())
        for trial, history in zip(result.trials, result.histories, strict=True):
            self.assertEqual(trial.scores, history.result.final_scores)
            self.assertEqual(trial.rankings, history.result.rankings)
            self.assertEqual(trial.winners, history.result.winners)
            self.assertEqual(trial.deal_count, history.result.deal_count)
            self.assertEqual(trial.threshold_seats, tuple(seat for seat, score in enumerate(trial.scores)
                                                         if score >= config.ruleset.game.score_limit))
        for stats in result.statistics:
            self.assertEqual(stats.performance.appearances, 8)
            wins = sum(trial.strategy_slots_by_seat.index(stats.slot) in trial.winners for trial in result.trials)
            self.assertEqual(stats.performance.first_place_count, wins)
            self.assertEqual(stats.performance.win_rate, wins / 8)
            expected_length = sum(trial.deal_count for trial in result.trials) / 8
            self.assertEqual(stats.performance.mean_game_length, expected_length)
            self.assertEqual(sum(seat.performance.threshold_count for seat in stats.by_seat),
                             stats.performance.threshold_count)
            self.assertIsNone(stats.fixed_deals_rank)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "experiment.json"
            result.export_json(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["config"]["seed"], config.seed)
            self.assertEqual(data["config"]["ruleset"]["name"], "standard")
            self.assertEqual(len(data["histories"]), 8)
            self.assertEqual(data["trials"][0]["game_seed"], data["histories"][0]["seed"])

    def test_partial_rotation_and_optional_history(self):
        result = Evaluation(self.config(EvaluationMode.FIXED_DEALS, 1, False)).run()
        self.assertEqual(len(result.trials), 1)
        self.assertEqual(result.histories, ())
        for stats in result.statistics:
            unused = [seat for seat in stats.by_seat if seat.performance.appearances == 0]
            self.assertEqual(len(unused), 3)
            self.assertTrue(all(seat.performance.mean_score is None for seat in unused))
