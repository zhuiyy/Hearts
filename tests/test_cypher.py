"""Cypher decisions on public prefixes and constrained endgames."""

from dataclasses import replace
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from hearts.core.card import QUEEN_OF_SPADES, Suit
from hearts.core.trick import CardPlay, TrickRecord
from hearts.strategies import strategy_factory

if find_spec("numpy"):
    from hearts.strategies.cypher.API import Cypher, _forced_cover
    from hearts.strategies.rubis_v1.memory import CARDS, DealMemory
    from hearts.strategies.rubis_v1_6.API import RubisV16
    from tests.test_rubis_v1_6 import four_hearts, position


def _queen_lead(spades):
    # Two players showed out on trick nine. The remaining opponent has
    # either K/A (forced cover) or 10/K (can duck). H2 is safe in both cases.
    obs = position(251, 4, [], [])
    rows = [range(i, i + 4) for i in (0, 4, 8, 13, 17, 21, 39, 43)]
    rows.extend([(*spades, 27, 28), (29, 30, 31, 32), (36, 33, 34, 35)])
    leader = 0
    tricks = []
    for row in rows:
        plays = tuple(CardPlay((leader + j) % 4, CARDS[i]) for j, i in enumerate(row))
        trick = TrickRecord(leader, plays)
        leader = obs.public.ruleset.get_trick_winner(trick)
        tricks.append(replace(trick, winner=leader))
    tricks.append(TrickRecord(leader, ()))
    public = replace(obs.public, current_seat=leader, tricks=tuple(tricks))
    hand = (CARDS[26], QUEEN_OF_SPADES)
    return replace(obs, seat=leader, public=public, hand=hand, legal_cards=hand)


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class CypherTests(unittest.TestCase):
    def test_preserve_safe_queen_only_if_chosen(self):
        discard = position(16829437662619343503, 7,
                           [[20, 23, 34], [50, 49, 38], [51, 32, 8], [37, 36, 12]],
                           [0, 7, 10, 9, 15, 22, 19, 23, 41, 44, 45, 48, 43, 42, 50, 51,
                            21, 13, 20, 18, 4, 5, 2])
        keep = position(251, 4, [], [0, 10, 5, 3, 8, 4, 7, 9, 20, 18, 24, 14,
                                     19, 17, 22, 13, 12, 11, 2])
        for obs, expected in ((discard, QUEEN_OF_SPADES), (keep, CARDS[38])):
            with self.subTest(expected=expected):
                self.assertIn(QUEEN_OF_SPADES, obs.legal_cards)
                self.assertIn(CARDS[38], obs.legal_cards)
                base = RubisV16(42)
                bot = strategy_factory("cypher")(seed=42)
                self.assertEqual(base.choose_play(obs), expected)
                self.assertEqual(bot.choose_play(obs), expected)
                self.assertEqual(bot._rng.getstate(), base._rng.getstate())

    def test_queen_lead_requires_proof_even_when_v16_prefers_it(self):
        safe = _queen_lead((47, 48))
        base = RubisV16(42)
        self.assertEqual(base.choose_play(safe), QUEEN_OF_SPADES)
        self.assertEqual(Cypher(42).choose_play(safe), QUEEN_OF_SPADES)
        unsafe = _queen_lead((48, 51))
        bot = Cypher(42)
        # Keep the same predicted ranking and change only the proof of safety.
        with patch.object(bot.playing, "evaluate", return_value=base.last_scores):
            self.assertEqual(bot.choose_play(unsafe), CARDS[26])

    def test_heart_only_discard_keeps_v16_rank_choice(self):
        obs = position(112, 4, [], [0, 2, 12, 7, 42, 43, 41, 50, 15, 17, 25, 24,
                                    8, 3, 4, 6, 1, 11, 9, 10, 20, 22, 21, 23,
                                    34, 26, 28, 38, 49, 32, 46, 47, 51, 31, 39])
        hearts = tuple(c for c in obs.legal_cards if c.suit == Suit.HEARTS)
        self.assertEqual(len(hearts), 2)
        self.assertNotIn(RubisV16(42).choose_play(obs), hearts)
        expected = RubisV16(42).choose_play(replace(obs, legal_cards=hearts))
        bot = Cypher(42)
        self.assertEqual(bot.choose_play(obs), expected)
        self.assertEqual({s.card for s in bot.last_scores}, set(hearts))

    def test_lead_low_only_with_forced_cover(self):
        prefix = [0, 5, 12, 11, 40, 41, 42, 44, 14, 17, 15, 20, 16, 18, 23, 25,
                  43, 45, 37, 46, 30, 28, 27, 29, 47, 48, 50, 21, 39, 3, 49, 33]
        low = position(3303776871643413945, 12, [], prefix[:28])
        self.assertEqual(Cypher(42).choose_play(low), CARDS[26])
        high = position(3303776871643413945, 12, [], prefix)
        others = tuple(c for c in high.legal_cards if c.suit != Suit.HEARTS)
        self.assertTrue(0 < len(others) < len(high.legal_cards))
        expected = RubisV16(42).choose_play(replace(high, legal_cards=others))
        self.assertEqual(Cypher(42).choose_play(high), expected)

    def test_no_filter_for_mandatory_suit_or_opening_card(self):
        for obs in (four_hearts(), position(251, 4, [], [])):
            self.assertEqual(Cypher(42).choose_play(obs), RubisV16(42).choose_play(obs))

    def test_cover_checks_joint_capacity_and_known_owners(self):
        # Each opponent has two cards. One H2 cannot shelter two seats.
        for outside, forced in [([26, 32, 37], True), ([26, 37], False),
                                ([32], True), ([], False)]:
            memory = DealMemory()
            memory.remaining_counts = [2] * 4
            memory.possible_owners = [0] * 52
            memory.possible_owners[27] = memory.possible_owners[12] = 1
            for i in outside + list(range(6 - len(outside))):
                memory.possible_owners[i] = 0b1110
            before = memory.possible_owners.copy()
            self.assertEqual(_forced_cover(memory, 0, CARDS[27]), forced)
            self.assertEqual(memory.possible_owners, before)
            if outside == [26, 37]:
                memory.possible_owners[26] = 0b0010
                memory.possible_owners[37] = 0b1100
                self.assertTrue(_forced_cover(memory, 0, CARDS[27]))
