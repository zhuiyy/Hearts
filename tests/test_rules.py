import json
from dataclasses import replace
from unittest import TestCase

from hearts.core.card import Card, Suit, TWO_OF_CLUBS, QUEEN_OF_SPADES, JACK_OF_DIAMONDS
from hearts.core.results import SettlementChoice, rank_scores
from hearts.core.rules import GameRules, PassDirection, PlayContext, RuleSet, ShootMoonMode
from hearts.core.trick import CardPlay, TrickRecord


def moon_tricks() -> tuple[TrickRecord, ...]:
    return tuple(TrickRecord(0, tuple(
        CardPlay(seat, Card(suit, rank)) for seat, suit in enumerate(Suit)
    ), 0) for rank in range(2, 15))


class RulesTests(TestCase):
    def setUp(self):
        self.rules = RuleSet.standard()
        self.club = Card(Suit.CLUBS, 3)
        self.heart = Card(Suit.HEARTS, 3)
        self.diamond = Card(Suit.DIAMONDS, 3)
        self.first_trick = TrickRecord(0, (CardPlay(0, TWO_OF_CLUBS),))

    def test_configuration_defaults_and_roundtrip(self):
        self.assertEqual(self.rules, RuleSet())
        self.assertEqual(RuleSet.from_dict(json.loads(json.dumps(self.rules.to_dict()))), self.rules)
        directions = [self.rules.passing.direction_for(number) for number in range(1, 6)]
        self.assertEqual(directions, [PassDirection.LEFT, PassDirection.RIGHT, PassDirection.ACROSS,
                                      PassDirection.HOLD, PassDirection.LEFT])
        self.assertEqual(GameRules().score_limit, 100)

    def test_invalid_configurations(self):
        cases = [
            {"unknown": True}, {"passing": []}, {"passing": {"pass_cycle": []}},
            {"passing": {"pass_cycle": ["diagonal"]}}, {"passing": {"pass_count": 14}},
            {"play": {"opening_lead": "any"}}, {"play": {"require_hearts_broken": "false"}},
            {"scoring": {"shoot_moon_mode": "invalid"}}, {"scoring": {"hearts_points": 1.5}},
            {"game": {"score_limit": 0}}, {"game": {"tie_policy": "seat_order"}},
        ]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                RuleSet.from_dict(data)

    def test_opening_follow_suit_and_forced_penalties(self):
        context = PlayContext(1, TrickRecord(0, ()), False)
        self.assertEqual(self.rules.get_legal_cards((self.club, TWO_OF_CLUBS), context), (TWO_OF_CLUBS,))
        context = PlayContext(1, self.first_trick, False)
        self.assertEqual(self.rules.get_legal_cards((self.club, self.heart, self.diamond), context), (self.club,))
        self.assertEqual(self.rules.get_legal_cards((self.heart, QUEEN_OF_SPADES, self.diamond), context),
                         (self.diamond,))
        self.assertEqual(self.rules.get_legal_cards((self.heart, QUEEN_OF_SPADES), context),
                         (self.heart, QUEEN_OF_SPADES))

    def test_hearts_broken_lead_and_queen_discard(self):
        context = PlayContext(2, TrickRecord(0, ()), False)
        self.assertEqual(self.rules.get_legal_cards((self.heart, self.diamond), context), (self.diamond,))
        self.assertEqual(self.rules.get_legal_cards((self.heart,), context), (self.heart,))
        self.assertEqual(self.rules.get_legal_cards((self.heart, self.diamond), replace(context, hearts_broken=True)),
                         (self.heart, self.diamond))
        context = PlayContext(2, self.first_trick, False)
        self.assertEqual(self.rules.get_legal_cards((QUEEN_OF_SPADES, self.heart), context),
                         (QUEEN_OF_SPADES, self.heart))
        rules = replace(self.rules, play=replace(self.rules.play, allow_queen_spades_before_break=False))
        self.assertEqual(rules.get_legal_cards((QUEEN_OF_SPADES, self.heart), context), (self.heart,))
        self.assertEqual(rules.get_legal_cards((QUEEN_OF_SPADES,), context), (QUEEN_OF_SPADES,))

        queen_trick = TrickRecord(0, (CardPlay(0, TWO_OF_CLUBS), CardPlay(1, QUEEN_OF_SPADES)))
        self.assertFalse(self.rules.play_context((queen_trick,)).hearts_broken)
        rules = replace(self.rules, play=replace(self.rules.play, queen_spades_breaks_hearts=True))
        self.assertTrue(rules.play_context((queen_trick,)).hearts_broken)
        heart_trick = TrickRecord(0, queen_trick.plays + (CardPlay(2, self.heart),))
        self.assertTrue(self.rules.play_context((heart_trick,)).hearts_broken)

    def test_trick_winner_ignores_non_lead_suits(self):
        trick = TrickRecord(2, (
            CardPlay(2, self.club), CardPlay(3, Card(Suit.SPADES, 14)),
            CardPlay(0, Card(Suit.CLUBS, 10)), CardPlay(1, self.heart),
        ))
        self.assertEqual(self.rules.get_trick_winner(trick), 0)

    def test_moon_settlement_modes_and_card_points(self):
        tricks = moon_tricks()
        self.assertEqual(self.rules.get_moon_shooter(tricks), 0)
        with self.assertRaises(ValueError):
            self.rules.calculate_scores(tricks)
        for mode, choice, expected in (
            (ShootMoonMode.SUBTRACT_SELF, SettlementChoice.SUBTRACT_SELF, (-26, 0, 0, 0)),
            (ShootMoonMode.ADD_TO_OTHERS, SettlementChoice.ADD_TO_OTHERS, (0, 26, 26, 26)),
        ):
            with self.subTest(mode=mode):
                self.assertEqual(self.rules.calculate_scores(tricks, choice).score_deltas, expected)
                rules = replace(self.rules, scoring=replace(self.rules.scoring, shoot_moon_mode=mode))
                self.assertEqual(rules.calculate_scores(tricks).score_deltas, expected)
                self.assertEqual(rules.calculate_scores(tricks).settlement_choice, choice)
                with self.assertRaises(ValueError):
                    rules.calculate_scores(tricks, next(option for option in SettlementChoice if option != choice))
        self.assertEqual(self.rules.scoring.points(JACK_OF_DIAMONDS), 0)
        rules = replace(self.rules, scoring=replace(self.rules.scoring, jack_diamonds_points=-10))
        self.assertEqual(rules.calculate_scores(tricks, SettlementChoice.SUBTRACT_SELF).score_deltas, (-36, 0, 0, 0))

    def test_shared_rankings(self):
        self.assertEqual(rank_scores((100, 60, 60, 80)), (4, 1, 1, 3))
        self.assertEqual(rank_scores((-26, 0, 0, 0)), (1, 2, 2, 2))
