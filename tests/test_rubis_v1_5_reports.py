"""Verify card-risk denominators and aggregation of repeated paired deals."""

from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("numpy") and find_spec("PIL"), "requires NumPy and Pillow")
class RiskMapTests(unittest.TestCase):
    def test_snapshot_and_pooled_denominators(self):
        from hearts.strategies.rubis_v1_5.risk_maps import load_counts, metrics, per_card

        old, new = load_counts()
        for cube in old, new:
            self.assertAlmostEqual(per_card(cube).sum(), 26)
            self.assertIsNone(metrics(cube[0, 1])["expected_penalty"])
            self.assertEqual(metrics(cube[0, 0])["expected_penalty"], 0)
            self.assertEqual(metrics(cube[49].sum(axis=0))["p_pig_given_win"], 1)
        self.assertAlmostEqual(per_card(new)[3, 10], 3.055, places=3)
        self.assertAlmostEqual(per_card(old)[3, 10], 6.728, places=3)

    def test_pig_uses_all_plays_for_raw_risk(self):
        import numpy as np
        from hearts.strategies.rubis_v1_5.risk_maps import metrics

        hist = np.array([9, 0, 1] + [0]*8)
        self.assertEqual(metrics(hist)["expected_penalty"], 1.3)
        self.assertEqual(metrics(hist)["p_pig_given_win"], 1)
        self.assertEqual(metrics(hist)["p_catch_pig"], .1)


@unittest.skipUnless(find_spec("numpy") and find_spec("scipy"), "requires research dependencies")
class PairedPanelTests(unittest.TestCase):
    def test_same_deck_across_layouts_and_versions_is_one_unit(self):
        import numpy as np
        from hearts.strategies.rubis_v1_5.win7_report import HAND, GAME, summary

        hands = np.zeros((4, 48, 2, len(HAND)))
        games = np.zeros((4, 4, 2, len(GAME)))
        new = hands.copy()
        new[:, :, 1, HAND.index("score")] = np.arange(48)
        new[0, :, 0, HAND.index("score")] = 4
        result = summary((hands, games), (new, games))
        avg = result["balanced"]
        self.assertEqual(avg["gap"]["score"]["n"], 48)
        self.assertEqual(avg["win_gap"]["n"], 4)
        self.assertEqual(avg["gap"]["score"]["mean"], 22.5)
        self.assertEqual(avg["change"]["score"]["mean"], 1)
        self.assertEqual(avg["gap_change"]["score"]["mean"], 22.5)
        self.assertEqual(result["WRRR"]["gap"]["score"]["mean"], 19.5)


if __name__ == "__main__":
    unittest.main()
