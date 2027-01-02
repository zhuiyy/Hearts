import unittest
from dataclasses import replace
from importlib.util import find_spec

from hearts.core.card import Card, Suit
from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.results import SettlementChoice
from hearts.core.rules import RuleSet
from hearts.strategies import strategy_factory
from hearts.web.session import catalog


@unittest.skipUnless(find_spec("numpy"), "learner requires NumPy")
class LearnerTests(unittest.TestCase):
    def setUp(self):
        self.factory = strategy_factory("learner")
        scores = (26, 74, 80, 0)
        players = [Player(PlayerState(i, scores[i]), self.factory(seed=i)) for i in range(4)]
        self.deal = Deal(players, RuleSet.standard(), seed=42)
        self.deal.deal_cards()
        self.bot = players[0].strategy

    def test_reference_pass(self):
        # Values from the JS implementation of the same checkpoint.
        obs = self.deal.get_observation(0)
        expected = (Card(Suit.CLUBS, 8), Card(Suit.CLUBS, 14), Card(Suit.DIAMONDS, 13))
        self.assertEqual(self.bot.choose_pass(obs), expected)
        self.assertEqual(self.factory(seed=99).choose_pass(replace(obs, hand=obs.hand[::-1])), expected)
        decision = self.bot.analyze(obs)
        self.assertAlmostEqual(decision.scores[1], -0.5200944, places=4)
        self.assertAlmostEqual(decision.margins[0], -3.018896, places=4)
        self.assertLess(decision.scores[2], -1e8)

    def test_play_and_ownership(self):
        import numpy as np
        from hearts.strategies.learner.features import INDEX

        self.deal.pass_cards()
        self.deal.start_play()
        for turn in range(52):
            obs = self.deal.get_observation(self.deal.state.current_seat)
            if turn in (0, 16, 22):
                decision = self.bot.analyze(obs)
                played = {p.card for t in obs.public.tricks for p in t.plays}
                for c, i in INDEX.items():
                    row = decision.ownership[i]
                    self.assertAlmostEqual(row.sum(), float(c not in played), places=5)
                    if c in obs.hand:
                        self.assertEqual(row[0], 1)
                for record in obs.pass_history:
                    if record.sender == obs.seat:
                        for card in set(record.cards) - played:
                            self.assertEqual(decision.ownership[INDEX[card], 1], 1)
                if turn == 16:
                    self.assertEqual(decision.scores.argmax(), 1)
                    self.assertEqual(self.bot.choose_play(obs), Card(Suit.CLUBS, 13))
                if turn == 22:
                    self.assertEqual(decision.scores.argmax(), 2)
                    self.assertEqual(self.bot.choose_play(obs), Card(Suit.DIAMONDS, 2))
                    self.assertTrue(np.isneginf(decision.scores[1]))
            self.deal.play_next()
        self.assertEqual(len(self.deal.state.tricks), 13)
        self.deal.settle()

    def test_settlement(self):
        obs = self.deal.get_observation(0)
        self.assertEqual(self.bot.choose_settlement(obs), SettlementChoice.SUBTRACT_SELF)
        public = replace(obs.public, scores=(25, 74, 80, 0))
        self.assertEqual(self.bot.choose_settlement(replace(obs, public=public)), SettlementChoice.ADD_TO_OTHERS)

    def test_catalog(self):
        entry = next(item for item in catalog() if item["id"] == "learner")
        self.assertEqual(entry["name"], "老衲")
        self.assertTrue(entry["available"])
