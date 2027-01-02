import unittest
from unittest.mock import patch

import numpy as np

from hearts.strategies.rubis_v1.passing_risk import (
    GENERAL_SHAPE, CLUB_SHAPE, HIGH_SPADE_SHAPE, reduce_chunk,
)
from hearts.strategies.rubis_v1.playing_risk import trajectory_observations
from hearts.evaluation.experiments.e03.collect import allocate, simulate, validate, ENVIRONMENTS
from hearts.evaluation.experiments.e03.analysis import known_arrays, Reduction, Exchange


class E03Test(unittest.TestCase):
    def test_random_trajectory_and_reducers(self):
        # Exercise all directions without depending on excluded V1 risk artifacts.
        a = allocate(4)
        with patch.dict(ENVIRONMENTS, {"test": 0}):
            for i in range(4):
                simulate(a, i, i+1, 42, "test")
            validate(a, "test")
        data = known_arrays(a)
        reduction = Reduction()
        reduction.add(a, data, np.ones((4,52),bool), np.ones((4,4),bool))
        records = a["records"].reshape(-1)
        general = np.zeros(GENERAL_SHAPE,dtype=np.int64)
        clubs = np.zeros(CLUB_SHAPE,dtype=np.int64)
        spades = np.zeros(HIGH_SPADE_SHAPE,dtype=np.int64)
        reduce_chunk(records,general,clubs,spades)
        np.testing.assert_array_equal(reduction.general,general)
        np.testing.assert_array_equal(reduction.clubs,clubs)
        np.testing.assert_array_equal(reduction.spades,spades)
        features, eh, eq, h, q = trajectory_observations(records)
        for metric, eligible, label in (("hearts",eh,h),("pig",eq,q)):
            _, counts, totals = reduction.sparse[metric][0]
            self.assertEqual(counts.sum(), eligible.sum())
            self.assertEqual(totals.sum(), label[eligible].sum())
        self.assertEqual(reduction.chosen.sum(),208)
        self.assertTrue(np.all(reduction.chosen <= reduction.legal))
        exchange=Exchange()
        exchange.add(a)
        self.assertEqual(exchange.received.sum(),36)
        self.assertEqual(exchange.sent.sum(),36)
        self.assertEqual(exchange.available.sum(),4*3*39)
        self.assertEqual(exchange.held.sum(),4*3*13)


if __name__ == "__main__":
    unittest.main()
