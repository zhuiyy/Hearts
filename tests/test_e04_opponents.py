"""Decision-level checks for the four peers of Rubis V1."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from random import Random
from unittest.mock import Mock, patch

from hearts.core.card import Card, Suit, TWO_OF_CLUBS, QUEEN_OF_SPADES
from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import PlayContext, RuleSet
from hearts.core.trick import CardPlay, TrickRecord
from hearts.strategies import strategy_factory

if find_spec("numpy") is not None:
    import numpy as np

    from hearts.evaluation.experiments.e04.legacy.anti_moon_rubis.API import AntiMoonRubis, has_points, heart_probability
    from hearts.evaluation.experiments.e04.legacy.greedy_rubis_v1 import GreedyRubisV1
    from hearts.evaluation.experiments.e04.legacy.mad_rubis_v1 import MadRubisV1
    from hearts.evaluation.experiments.e04.legacy.moon import MoonStrategy
    from hearts.evaluation.experiments.e04.legacy.moon.passing import _heart_control
    from hearts.strategies.rubis_v1.API import RubisV1
    from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX
    from hearts.strategies.rubis_v1.passing import _Scenarios
    from hearts.strategies.rubis_v1.playing import PlayScore, current_trick_risks
    from hearts.evaluation.experiments.e03.collect import seeds


def make_deal(seed=2, number=1, strategies=None):
    if strategies is None:
        strategies = [strategy_factory("random")(i) for i in range(4)]
    players = [Player(PlayerState(i), strategy) for i, strategy in enumerate(strategies)]
    deal = Deal(players, RuleSet.standard(), seed, number)
    deal.deal_cards()
    if number % 4 == 0:
        deal.start_play()
    return deal


@unittest.skipUnless(find_spec("numpy"), "Rubis strategies require NumPy")
class RubisVariantTests(unittest.TestCase):
    def test_moon_passing_example_and_legal_opening(self):
        observation = make_deal().get_observation(0)
        moon = MoonStrategy(42)
        scores = moon.passing.evaluate(observation, Random(42).getrandbits(64))
        self.assertEqual(len(scores), 286)
        best = scores[0]
        self.assertEqual(best.cards, tuple(Card(Suit.HEARTS, r) for r in (2, 6, 7)))
        self.assertAlmostEqual(best.loss, -16.49482, places=4)
        sent_two = next(s for s in scores if TWO_OF_CLUBS in s.cards)
        self.assertAlmostEqual(sent_two.opening, 0.0765614, places=6)
        self.assertAlmostEqual(sent_two.loss, -14.917975, places=4)
        for s in scores:
            self.assertAlmostEqual(s.loss, -s.hearts - 13*s.pig - 0.25*s.void - 2*s.anti_moon + s.opening)
            if TWO_OF_CLUBS not in s.cards:
                self.assertEqual(s.opening, 0.0)

    def test_moon_control_counts_only_top_three_including_short_suits(self):
        # Original hand contains all hearts, so the other opponents are void.
        # The recipient has just the three sent hearts H2, H5, H9.
        scenarios = _Scenarios(tuple(range(26, 39)), 1, 2, 42)
        passed = (26, 29, 33)
        counts = scenarios.recipient_counts + [0, 0, 3, 0]
        for hearts, expected in [((), 0), ((27,), 1/3), ((27, 30), 1),
                                  ((27, 30, 34, 38), 2 + 2/3)]:
            hand = np.array([list(hearts) + list(range(13 - len(hearts)))])
            self.assertAlmostEqual(_heart_control(hand, passed, scenarios, counts), expected, places=6)

    def test_moon_keeps_maximizing_after_opponent_takes_points(self):
        deal = make_deal(42, 4)
        for _ in range(52):
            obs = deal.get_observation(deal.state.current_seat)
            if len(obs.legal_cards) > 1 and any(
                t.winner is not None and t.winner != obs.seat
                and any(obs.public.ruleset.scoring.points(p.card) for p in t.plays)
                for t in obs.public.tricks
            ):
                ordinary, moon = RubisV1(8, samples=8), MoonStrategy(8, samples=8)
                ordinary.choose_play(obs)
                chosen = moon.choose_play(obs)
                if ordinary.last_scores[0].loss != ordinary.last_scores[-1].loss:
                    self.assertEqual(chosen, max(ordinary.last_scores, key=lambda s: s.loss).card)
                    self.assertEqual(moon.last_scores[0].loss, ordinary.last_scores[-1].loss)
                    return
            deal.play_next()
        self.fail("expected an informative decision after an opponent took points")

    def test_mad_probability_and_zero_matches_v1(self):
        self.assertEqual(MadRubisV1().theta, 2/13)
        for theta in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                MadRubisV1(theta=theta)
        parameters = dict(seed=14, incoming_samples=2, allocations_per_incoming=2, samples=8)
        v1, mad = RubisV1(**parameters), MadRubisV1(theta=0, **parameters)
        obs = make_deal().get_observation(0)
        self.assertEqual(v1.choose_pass(obs), mad.choose_pass(obs))
        deal = make_deal(42, 4)
        deal.play_next()
        obs = deal.get_observation(deal.state.current_seat)
        self.assertGreater(len(obs.legal_cards), 1)
        self.assertEqual(v1.choose_play(obs), mad.choose_play(obs))
        self.assertEqual(v1.last_scores, mad.last_scores)

    def test_mad_one_draw_per_decision_and_remembers_real_pass(self):
        mad = MadRubisV1(17, theta=1)
        mad._deviation_rng = Mock(wraps=mad._deviation_rng)
        deal = make_deal(strategies=[mad] + [strategy_factory("random")(i) for i in range(3)])
        hand = deal.get_observation(0).hand
        deal.pass_cards()
        mad._deviation_rng.sample.assert_called_once_with(hand, 3)
        sent = next(p for p in deal.state.passing if p.sender == 0)
        deal.start_play()
        for _ in range(52):
            deal.play_next()
        self.assertEqual(mad._deviation_rng.random.call_count, 14)
        self.assertEqual(mad._deviation_rng.choice.call_count, 13)
        for card in sent.cards:
            self.assertEqual(abs(mad.memory.card_locations[CARD_INDEX[card]]), sent.receiver + 1)
        self.assertFalse(mad.last_scores)

    def test_greedy_draws_only_among_equal_minima_without_remaining_risk(self):
        obs = make_deal(number=4).get_observation(0)
        d3, d7, dj, dq, dk = (Card(Suit.DIAMONDS, rank) for rank in (3, 7, 11, 12, 13))
        table = TrickRecord(1, (CardPlay(1, dq), CardPlay(2, CARDS[26]), CardPlay(3, CARDS[13])))
        obs = replace(obs, public=replace(obs.public, current_seat=0, tricks=(TrickRecord(0, ()), table)),
                      legal_cards=(dk, dj, d7, d3))
        greedy = GreedyRubisV1(42)
        greedy.playing.risk = Mock()
        rng = Mock(spec=Random)
        rng.choice.side_effect = lambda options: options[1]
        with patch("hearts.evaluation.experiments.e04.legacy.greedy_rubis_v1.API.sample_allocations", return_value=np.zeros((1, 52))):
            scores = greedy.playing.evaluate(obs, Mock(), rng)
        rng.choice.assert_called_once()
        self.assertEqual([s.card for s in rng.choice.call_args.args[0]], [d3, d7, dj])
        self.assertEqual(scores[0].card, d7)
        self.assertEqual([s.current_risk for s in scores], [0, 0, 0, 1])
        greedy.playing.risk.estimate.assert_not_called()

    def test_anti_moon_real_example_deal_84(self):
        # Replay only V1 actions. Score them in parallel, without any saved E03 data.
        deck, strategy_seeds, _ = seeds(42, 84)
        deal = make_deal(deck, 84, [RubisV1(s) for s in strategy_seeds])
        anti = AntiMoonRubis(strategy_seeds[0])
        for _ in range(14):
            if deal.state.current_seat == 0:
                anti.choose_play(deal.get_observation(0))
            deal.play_next()
        obs = deal.get_observation(0)
        self.assertFalse(has_points(obs))
        self.assertEqual(deal.players[0].choose_play(obs), Card(Suit.CLUBS, 3))
        self.assertEqual(anti.choose_play(obs), Card(Suit.CLUBS, 6))
        six, three = anti.last_scores
        self.assertAlmostEqual(six.heart_probability, 0.375)
        self.assertAlmostEqual(six.trick_risks[0].hearts, 0.396875)
        self.assertAlmostEqual(six.trick_risks[0].pig, 0.002734375)
        self.assertAlmostEqual(six.loss, 4.8309538159)
        self.assertAlmostEqual(three.loss, 5.2823195085)

    def test_anti_moon_switch_is_personal_and_per_deal(self):
        obs = make_deal(number=4).get_observation(0)
        anti = AntiMoonRubis(1, samples=4)
        heart = Card(Suit.HEARTS, 2)
        for penalty in [heart, QUEEN_OF_SPADES]:
            taken = TrickRecord(0, tuple(CardPlay(i, card) for i, card in
                                         enumerate([CARDS[12], CARDS[3], CARDS[4], penalty])), 0)
            public = replace(obs.public, tricks=(taken, TrickRecord(0, ())), current_seat=0)
            mine = replace(obs, public=public)
            self.assertTrue(has_points(mine))
            with patch("hearts.strategies.rubis_v1.playing.PlayingV1.evaluate", return_value=()) as baseline:
                anti.playing.evaluate(mine, anti.memory, Random(7))
                baseline.assert_called_once()
            other = replace(taken, winner=1)
            self.assertFalse(has_points(replace(obs, public=replace(public, tricks=(other, other)))))
        fresh = make_deal(19, 8)
        fresh.play_next()
        later = fresh.get_observation(fresh.state.current_seat)
        self.assertFalse(has_points(later))
        self.assertFalse(any(type(s) is PlayScore for s in anti.playing.evaluate(later, anti.memory, Random(2))))

    def test_anti_moon_probability_matches_exhaustive_legal_replies(self):
        rules = RuleSet.standard()
        obs = make_deal(number=4).get_observation(0)
        # Two possible void discards, a higher club, first-trick restrictions,
        # an unavoidable penalty and a heart already on the table.
        for number, previous, candidate, hands in [
            (2, (1,), 10, ((26, 13), (27, 14))),
            (2, (), 10, ((26, 13), (27, 14), (2, 11))),
            (1, (0,), 10, ((26, 13), (27, 49))),
            (2, (1, 26), 10, ((27, 14),)),
            (2, (28, 35), 31, ((29, 14),)),
            (2, (28, 35, 36), 38, ()),
        ]:
            with self.subTest(number=number, previous=previous):
                seat = len(previous)
                plays = tuple(CardPlay(i, CARDS[c]) for i, c in enumerate(previous))
                table = (TrickRecord(0, ()),) * (number - 1) + (TrickRecord(0, plays),)
                current = replace(obs, public=replace(obs.public, tricks=table, current_seat=seat), seat=seat)
                card = CARDS[candidate]
                placed = plays + (CardPlay(seat, card),)
                context = PlayContext(number, TrickRecord(0, placed), number > 1)
                owners = np.full((1, 52), -1)
                choices = []
                for i, hand in enumerate(hands, seat + 1):
                    owners[0, list(hand)] = i
                    choices.append(rules.get_legal_cards(tuple(CARDS[c] for c in hand), context))
                outcomes = []
                for replies in product(*choices):
                    full = placed + tuple(CardPlay(i, c) for i, c in enumerate(replies, seat + 1))
                    won = rules.get_trick_winner(TrickRecord(0, full)) == seat
                    outcomes.append(won and any(p.card.suit == Suit.HEARTS for p in full))
                own = current_trick_risks(current, card, owners)[seat]
                self.assertAlmostEqual(heart_probability(current, card, owners, own), np.mean(outcomes))
