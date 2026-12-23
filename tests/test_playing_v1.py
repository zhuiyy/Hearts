import importlib.util
from collections import Counter
from itertools import product
from random import Random
from unittest import TestCase, skipUnless


@skipUnless(importlib.util.find_spec("numpy") is not None, "Playing V1 requires the research extra")
class PlayingV1Tests(TestCase):
    def test_constrained_sampling_matches_all_feasible_assignments(self):
        from hearts.strategies.rubis_v1.memory import DealMemory
        from hearts.strategies.rubis_v1.sampling import sample_allocations

        memory = DealMemory()
        memory.card_locations = [-1] * 52
        memory.card_locations[:3] = [0, 0, 0]
        memory.possible_owners = [0] * 52
        memory.possible_owners[:3] = [0b0110, 0b1110, 0b1100]
        memory.remaining_counts = [0, 1, 1, 1]
        samples = sample_allocations(memory, 0, 3000, Random(42))
        frequencies = Counter(tuple(row[:3]) for row in samples)
        self.assertEqual(set(frequencies), {(1, 2, 3), (1, 3, 2), (2, 1, 3)})
        self.assertTrue(all(850 < count < 1150 for count in frequencies.values()))
        self.assertTrue((samples[:, 3:] == -1).all())

    def test_exact_trick_risk_matches_enumerated_replies(self):
        import numpy as np

        from hearts.core.card import Suit, QUEEN_OF_SPADES
        from hearts.core.deal import Deal
        from hearts.core.player import Player, PlayerState
        from hearts.core.rules import PlayContext, RuleSet
        from hearts.core.trick import CardPlay, TrickRecord
        from hearts.strategies.random import create_strategy
        from hearts.strategies.rubis_v1.memory import CARD_INDEX
        from hearts.strategies.rubis_v1.playing import current_trick_risks

        rules = RuleSet.standard()
        players = tuple(Player(PlayerState(seat), create_strategy(seat)) for seat in range(4))
        deal = Deal(players, rules, 42, deal_number=4)
        deal.deal_cards()
        deal.start_play()
        for step in range(52):
            seat = deal.state.current_seat
            observation = deal.get_observation(seat)
            if step in (0, 1, 6, 20, 29, 46, 51):
                owners = np.full((1, 52), -1, dtype=np.int8)
                for player in players:
                    for card in player.state.hand:
                        owners[0, CARD_INDEX[card]] = player.state.seat
                for candidate in observation.legal_cards:
                    actual = current_trick_risks(observation, candidate, owners)
                    context = rules.play_context(observation.public.tricks)
                    trick = context.trick
                    played = trick.plays + (CardPlay(seat, candidate),)
                    future = [(trick.leader + pos) % 4 for pos in range(len(played), 4)]
                    options = [rules.get_legal_cards(players[index].state.hand,
                               PlayContext(context.trick_number, TrickRecord(trick.leader, played),
                                           context.hearts_broken)) for index in future]
                    expected = np.zeros((4, 3))
                    combinations = list(product(*options))
                    for replies in combinations:
                        complete = TrickRecord(trick.leader, played + tuple(
                            CardPlay(index, card) for index, card in zip(future, replies)))
                        winner = rules.get_trick_winner(complete)
                        expected[winner] += (1, sum(play.card.suit == Suit.HEARTS for play in complete.plays),
                                             any(play.card == QUEEN_OF_SPADES for play in complete.plays))
                    expected /= len(combinations)
                    np.testing.assert_allclose([(risk.win_probability, risk.hearts, risk.pig) for risk in actual],
                                               expected, atol=1e-12)
            deal.play_next()

    def test_trajectory_expansion_and_known_zero_labels(self):
        import numpy as np

        from hearts.core.rules import RuleSet
        from hearts.strategies.rubis_v1.e01 import RECORD_DTYPE, simulate_deal
        from hearts.strategies.rubis_v1.playing_risk import (
            LEVELS, encode, key_count, trajectory_observations,
        )

        rows = np.empty(3 * 52, dtype=RECORD_DTYPE)
        for index in range(3):
            simulate_deal(42, index + 1, RuleSet.standard(), rows[index * 52:(index + 1) * 52])
        features, eligible_h, eligible_q, hearts, pigs = trajectory_observations(rows)
        self.assertEqual(len(hearts), 3 * 312)
        # Each deal has four players with n retained cards at each n=1..12.
        np.testing.assert_array_equal(np.bincount(features["n"]), 12 * np.arange(1, 13))
        self.assertFalse(hearts[~eligible_h].any())
        self.assertFalse(pigs[~eligible_q].any())
        for levels in LEVELS.values():
            for parent, child in zip(levels, levels[1:]):
                np.testing.assert_array_equal(encode(features, child) // key_count(child[len(parent):]),
                                              encode(features, parent))
