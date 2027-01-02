import json
import unittest
from random import Random

import numpy as np

from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.strategies.rubis_v1.API import RubisV1
from hearts.evaluation.experiments.e05.collect import LAYOUTS, PairedRubis, record, seats, stream_seed
from hearts.evaluation.experiments.e05.analysis import (
    estimate, features, holm, paired, replay, validate_match,
)
from hearts.evaluation.experiments.e05.cross import alternative
from hearts.evaluation.experiments.e05.diagnosis import prepare, replace_one_lead
from hearts.strategies.win7.API import Win7Strategy


class E05Test(unittest.TestCase):
    def test_seats_and_units(self):
        for layout in LAYOUTS:
            for seat in range(4):
                self.assertEqual(sum(seats(layout, r)[seat] == "R" for r in range(4)), layout.count("R"))
        rows = [(n, dict(score=r+n), dict(score=0)) for n in range(8) for r in range(4)]
        summaries = paired(rows, ["score"])
        x = np.array(list(summaries.values()))[:, 0]
        contrast = estimate(x, np.arange(8) % 4)
        self.assertEqual(contrast["n"], 8)
        self.assertEqual(contrast["mean"], 5.)
        np.testing.assert_allclose(contrast["ci"], [2.2235549, 7.7764451], atol=1e-5)
        with self.assertRaises(ValueError):
            paired(rows[:-1], ["score"])
        tests = [{"p": p} for p in (.03, .01, .02)]
        holm(tests)
        np.testing.assert_allclose([r["holm"] for r in tests], [.04, .03, .04])

    def test_stopping_and_shared_win(self):
        match = dict(length=2, scores=[101, 7, 7, 10], ranks=[4, 1, 1, 3], winners=[1, 2],
                     deals=[dict(number=1, seed=1, direction="left", scores=[99, 4, 7, 10]),
                            dict(number=2, seed=2, direction="right", scores=[2, 3, 0, 0]),
                            dict(number=3, seed=3, direction="across", scores=[0, 0, 0, 26])])
        validate_match(match, [1, 2, 3], 3)
        match["deals"][0]["scores"][0] += 1
        with self.assertRaises(ValueError):
            validate_match(match, [1, 2, 3], 3)

    def test_cached_pass_and_play_memory(self):
        # Align the two independent streams with the corresponding draws from V1.
        rng = Random(19)
        cache = {}
        paired_agent = PairedRubis(rng.getrandbits(64), 0, cache)
        paired_agent.agent._rng.setstate(rng.getstate())
        def play(agent):
            players = tuple(Player(PlayerState(i), agent if i == 0 else Win7Strategy()) for i in range(4))
            deal = Deal(players, RuleSet.standard(), 97, 1)
            deal.run()
            return json.loads(json.dumps(record(deal.history)))
        row = play(paired_agent)
        self.assertEqual(row, play(RubisV1(seed=19)))
        self.assertEqual(len(cache), 1)
        replay(row)
        self.assertEqual(sum(s["queen"] for s in features(row)), 1)
        self.assertEqual(sum(s["hearts"] for s in features(row)), 13)
        self.assertEqual(alternative(row, 0, "WW", 0), play(Win7Strategy()))
        row["tricks"][0][-1] = -1
        with self.assertRaises(ValueError):
            replay(row)

    def test_moon_decomposition(self):
        # Synthetic trick labels isolate the -52 correction from raw points.
        row = dict(passes=[], scores=[-26, 0, 0, 0], moon=0,
                   tricks=[[0, *range(i, i+4), 0] for i in range(0, 52, 4)])
        shooter = features(row)[0]
        self.assertEqual((shooter["moon"], shooter["queen"], shooter["hearts"]), (1, 1, 13))

    def test_single_lead_counterfactual(self):
        # Block 2, deal 2. Keep the actual passes and V1 continuation.
        row = dict(number=2, seed=10499504600061254683,
                   passes=[[11, 34, 33], [38, 49, 51], [50, 37, 36], [10, 8, 29]])
        seed = stream_seed(20261225, 2, 2, 1, "play", 1)
        deal, agent = prepare(row, 1, seed)
        for _ in range(9):
            deal.play_next()
        self.assertAlmostEqual(agent.last_scores[0].trick_risks[1].pig, 0.0031013257576)
        deal.run()
        original = record(deal.history)
        changed = replace_one_lead(row, 1, seed, (2, 2, 1, 3, 0, 23, 13))
        self.assertEqual(original["tricks"][:2], changed["tricks"][:2])
        self.assertEqual(original["tricks"][2], [1, 23, 22, 21, 49, 1])
        self.assertEqual(changed["tricks"][2], [1, 13, 14, 15, 49, 3])
        self.assertEqual((original["scores"][1], changed["scores"][1]), (16, 2))
