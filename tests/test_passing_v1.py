import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless


@skipUnless(importlib.util.find_spec("numpy") is not None, "Passing V1 requires the research extra")
class PassingV1Tests(TestCase):
    def test_opening_relief_can_only_use_legal_cards(self):
        from hearts.core.card import Card, Suit, TWO_OF_CLUBS
        from hearts.core.rules import RuleSet
        from hearts.strategies.rubis_v1.passing import opening_legal_cards

        ca = Card(Suit.CLUBS, 14)
        ck = Card(Suit.CLUBS, 13)
        sa = Card(Suit.SPADES, 14)
        ha = Card(Suit.HEARTS, 14)
        rules = RuleSet.standard()
        self.assertEqual(opening_legal_cards((TWO_OF_CLUBS, ca, ck, sa), rules), (TWO_OF_CLUBS,))
        self.assertEqual(opening_legal_cards((ca, ck, sa), rules), (ca, ck))
        self.assertEqual(opening_legal_cards((sa, ha), rules), (sa,))

    def test_e01_reduction_and_candidate_scoring(self):
        import numpy as np

        from hearts.core.card import Card, Suit
        from hearts.core.deal import Deal
        from hearts.core.player import Player, PlayerState
        from hearts.core.rules import RuleSet
        from hearts.strategies.random import create_strategy
        from hearts.strategies.rubis_v1.e01 import RECORD_DTYPE, simulate_deal
        from hearts.strategies.rubis_v1.passing import PassingV1
        from hearts.strategies.rubis_v1.passing_risk import (
            GENERAL_SHAPE, CLUB_SHAPE, HIGH_SPADE_SHAPE, PassingRiskTable, reduce_chunk,
        )

        rules = RuleSet.standard()
        rows = np.empty(8 * 52, dtype=RECORD_DTYPE)
        for index in range(8):
            simulate_deal(42, index + 1, rules, rows[index * 52:(index + 1) * 52])
        general = np.zeros(GENERAL_SHAPE, dtype=np.int64)
        clubs = np.zeros(CLUB_SHAPE, dtype=np.int64)
        high_spades = np.zeros(HIGH_SPADE_SHAPE, dtype=np.int64)
        reduce_chunk(rows, general, clubs, high_spades)
        self.assertEqual(general.sum(), 8 * 52)
        self.assertTrue(np.all(general.sum(axis=(1, 2, 3)) == 8))
        self.assertTrue(np.array_equal(clubs.sum(axis=3), general[:13]))
        self.assertTrue(np.array_equal(high_spades.sum(axis=(1, 2, 3, 4)), general[49:].sum(axis=(1, 2))))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "risk.npz"
            np.savez_compressed(path, general=general, clubs=clubs, high_spades=high_spades,
                                first_trick=general.sum(axis=(1, 2)))
            risk = PassingRiskTable(path, min_samples=1)
            strategies = tuple(Player(PlayerState(seat), create_strategy(seat)) for seat in range(4))
            deal = Deal(strategies, rules, 42)
            deal.deal_cards()
            ha = Card(Suit.HEARTS, 14)
            seat = next(player.state.seat for player in strategies if ha in player.state.hand)
            observation = deal.get_observation(seat)
            evaluator = PassingV1(risk, incoming_samples=4, allocations_per_incoming=3)
            results = evaluator.evaluate(observation, seed=7)
            self.assertEqual(len(results), 286)
            self.assertEqual(len({item.cards for item in results}), 286)
            self.assertTrue(all(set(item.cards).issubset(observation.hand) for item in results))
            for result in results:
                self.assertAlmostEqual(result.loss, result.hearts + 13 * result.pig - 0.25 * result.void
                                       - 2 * result.anti_moon - result.opening)
                if ha not in result.cards:
                    self.assertAlmostEqual(result.anti_moon, 1.0)
            self.assertEqual(evaluator.choose_pass(observation, seed=7), results[0].cards)
            self.assertEqual(deal.get_observation(seat), observation)
