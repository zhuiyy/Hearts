import unittest
from itertools import product

import numpy as np

from hearts.evaluation.experiments.e04.collect import profiles, relative_payoff
from hearts.evaluation.experiments.e04.analysis import EmpiricalGame, evolve, solve_symmetric


class E04Test(unittest.TestCase):
    def test_relative_payoff_and_moon_settlement(self):
        ordinary = relative_payoff((0, 1, 12, 13))
        self.assertAlmostEqual(ordinary.sum(), 0.0)
        np.testing.assert_allclose(relative_payoff((-26, 0, 0, 0)),
                                   relative_payoff((0, 26, 26, 26)))
        self.assertEqual(len(profiles(6)), 126)

    def test_mixed_equilibrium_and_boundary_deviations(self):
        # Symmetric four-player zero-sum game where a rare strategy is favored.
        # The payoff of a policy must remain queryable at zero population mass.
        tensor = np.zeros((2, 2, 2, 2, 1))
        for ordered in product(range(2), repeat=4):
            count = ordered.count(0)
            factor = {0: 0, 1: 1, 2: 0, 3: -1, 4: 0}[count]
            tensor[ordered] = (4 - count) * factor if ordered[0] == 0 else -count * factor
        game = EmpiricalGame(("a", "b"), tensor)
        np.testing.assert_allclose(game.values(np.array([1., 0.])), [0., 3.])
        np.testing.assert_allclose(game.values(np.array([0., 1.])), [3., 0.])
        np.testing.assert_allclose(game.sampled_values([0., 1.], np.random.default_rng(42), 8), [3., 0.])
        equilibria = solve_symmetric(game)
        self.assertEqual(len(equilibria), 1)
        np.testing.assert_allclose(equilibria[0], [.5, .5], atol=1e-6)
        self.assertLess(game.gap(equilibria[0]), 1e-7)
        _, end, gap = evolve(game, [.8, .2], 300, .05, 42)[-1]
        np.testing.assert_allclose(end, [.5, .5], atol=.001)
        self.assertLess(gap, .001)


if __name__ == "__main__":
    unittest.main()
