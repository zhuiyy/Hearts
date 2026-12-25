import unittest
from dataclasses import replace

from hearts.core.card import Card, Suit
from hearts.core.deal import Deal
from hearts.core.observation import DealPhase, PrivateObservation, PublicState
from hearts.core.player import Player, PlayerState
from hearts.core.results import SettlementChoice
from hearts.core.rules import PassDirection, RuleSet
from hearts.core.trick import CardPlay, TrickRecord
from hearts.strategies import strategy_factory
from hearts.strategies.win7 import Win7Strategy


RULES = RuleSet.standard()
SUITS = {s.value[0].upper(): s for s in Suit}


def cards(text):
    return tuple(Card(SUITS[s], "23456789TJQKA".index(r) + 2) for s, r in text.split())


def position(hand, table, *history):
    tricks = []
    leader = 0
    for row in (*history, table):
        plays = tuple(CardPlay((leader + i) % 4, card) for i, card in enumerate(cards(row)))
        trick = TrickRecord(leader, plays)
        if len(plays) == 4:
            leader = RULES.get_trick_winner(trick)
            trick = replace(trick, winner=leader)
        tricks.append(trick)
    seat = tricks[-1].next_seat
    public = PublicState(RULES, (50, 1, 0, 1), 4, DealPhase.PLAYING, seat,
                         PassDirection.HOLD, (), tuple(tricks))
    legal = RULES.get_legal_cards(cards(hand), RULES.play_context(tricks))
    return PrivateObservation(public, seat, cards(hand), (), legal)


class Win7Tests(unittest.TestCase):
    def setUp(self):
        self.bot = strategy_factory("win7")(seed=42)

    def test_reference_example_toggles_ace_of_hearts(self):
        obs = position("CT SK SJ C8 D9 C4 S2 C6 DK CJ HA DT C9", "C2")
        self.assertEqual(self.bot.choose_pass(obs), cards("SK DK DT"))
        self.assertEqual(self.bot.choose_play(obs), cards("CJ")[0])
        self.assertEqual(self.bot.choose_settlement(obs), SettlementChoice.SUBTRACT_SELF)

    def test_mid_slot_preserves_original_hand_order(self):
        for pair in ("D5 D6", "D6 D5"):
            obs = position(f"D2 {pair} CJ C7 HT HK H5 S9 SK HQ", "", "C2 C4 C5 CA", "C3 C6 SQ CK")
            self.assertEqual(self.bot.choose_play(obs), cards(pair)[0])

    def test_any_single_opponent_can_trigger_defence(self):
        for table in ("SA", "SA S3", "SA S3 H6"):
            obs = position("S5 SQ SK C8 C9 CT CJ C6 C7 H4 H5", table, "C2 C3 CA C4", "D2 DA H2 D9")
            # SA removes SK from the safe set. Defence then prefers S5 to SQ.
            self.assertEqual(self.bot.choose_play(obs), cards("S5")[0])
            self.assertEqual(Win7Strategy(()).choose_play(obs), cards("SQ")[0])
            expected = "S5" if table == "SA S3 H6" else "SQ"
            self.assertEqual(Win7Strategy((1,)).choose_play(obs), cards(expected)[0])

    def test_no_defence_for_unsettled_split_or_own_points(self):
        first = "C2 C3 CA C4"
        hand = "S5 S9 D3 D4 D5 D6 C6 C7 H4 H5"
        for obs in (
            position(hand + " DT DJ", "SA H2", first),
            position(hand, "SA", first, "D2 DA SQ D9", "C5 H2 CK C8"),
            position(hand, "SA", first, "D2 DA SQ D9", "C5 C8 C9 CK"),
        ):
            self.assertEqual(self.bot.choose_play(obs), cards("S9")[0])

    def test_discard_and_first_trick_queen_restriction(self):
        hand = "SQ S9 DT D3 D4 D5 D6 H3 H4 H5 H6 H7"
        obs = position(hand + " H8", "C2")
        self.assertEqual(self.bot.choose_play(obs), cards("DT")[0])
        obs = position(hand, "C7", "C2 C3 C4 C5")
        self.assertEqual(self.bot.choose_play(obs), cards("SQ")[0])

    def test_four_pass_directions_and_seed_independence(self):
        def play(seed, number):
            players = [Player(PlayerState(i), strategy_factory("win7")(seed + i)) for i in range(4)]
            deal = Deal(players, RULES, 123, number)
            deal.run()
            return deal.history

        for number in range(1, 5):
            self.assertEqual(play(0, number), play(42, number))
