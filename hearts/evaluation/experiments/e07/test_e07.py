"""Fast checks for scheduling, checkpoint integrity and cumulative statistics."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from hearts.core.results import DealResult
from hearts.strategies import STRATEGY_LABELS

from .analysis import summarize
from .collect import prepare
from .records import play, restore, save, verify
from .schedule import AGENTS, schedule


class ScreeningTests(TestCase):
    def test_coverage_and_pair_counts(self):
        # E07 keeps its original nine entrants as the live catalog grows.
        self.assertCountEqual(AGENTS, (
            "win7", "random", "rubis_v1", "rubis_v1_5", "rubis_v1_6",
            "anti_moon_rubis", "mad_rubis", "moon", "greedy_rubis",
        ))
        self.assertTrue(set(AGENTS) <= STRATEGY_LABELS.keys())
        stages = schedule(2026122814)
        rows = []
        for n, stage in enumerate(stages, 1):
            self.assertEqual(len({frozenset(j.names) for j in stage}), 126)
            self.assertEqual(len({j.names for j in stage}), 3024)
            rows.extend((job, DealResult((3, 4, 7, 12))) for job in stage)
            summary = summarize(rows)
            self.assertEqual(summary["decks"], 756 * n)
            for a in AGENTS:
                stats = summary["agents"][a]
                self.assertAlmostEqual(stats["payoff"]["mean"], 0)
                self.assertEqual(stats["score"]["n"], 336 * n)
                self.assertEqual(stats["score"]["mean"], 6.5)
                self.assertEqual(len(summary["matrix"][a]), 8)
                for estimate in summary["matrix"][a].values():
                    self.assertEqual(estimate["n"], 126 * n)
                    self.assertEqual(estimate["mean"], 0)

    def test_scoring_and_incomplete_block(self):
        a, b, *_ = AGENTS
        jobs = schedule(8, True)[0]
        rows = []
        for job in jobs:
            shooter = job.names.index(a)
            scores = tuple(-26 if name == a else 0 for name in job.names)
            rows.append((job, DealResult(scores, shooter)))
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        summary = summarize(rows)
        self.assertEqual(summary["agents"][a]["moon"], 1)
        self.assertEqual(summary["agents"][b]["other"], 1)
        self.assertEqual(summary["agents"][a]["payoff"]["mean"], 26)
        self.assertEqual(summary["matrix"][a][b]["mean"], 26)
        self.assertEqual(summary["matrix"][b][a]["mean"], -26)

    def test_checkpoint(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prepare(root, {"seed": 4})
            prepare(root, {"seed": 4})
            with self.assertRaises(ValueError):
                prepare(root, {"seed": 5})
            for jobs in schedule(4, True):
                job = replace(jobs[0], names=("random",) * 4)
                path = root / (job.key + ".json")
                history = play(job)
                self.assertEqual(save(path, job, history), restore(path, job))
                with self.assertRaises(ValueError):
                    restore(path, replace(job, deck=job.deck + 1))
                history["public"]["tricks"][0]["winner"] = 99
                with self.assertRaises(ValueError):
                    verify(job, history)
                path.write_text(path.read_text().replace('"sha256":"', '"sha256":"bad'))
                with self.assertRaises(ValueError):
                    restore(path, job)
