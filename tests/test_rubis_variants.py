"""Decision-level tests for the registered Rubis variants."""

from dataclasses import replace
from itertools import combinations
from random import Random
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hearts.core.rules import RuleSet
from hearts.strategies import V16_VARIANTS, strategy_factory
from hearts.strategies.anti_moon_rubis.API import AntiMoonRubis, _point_risks
from hearts.strategies.greedy_rubis.API import GreedyRubis
from hearts.strategies.mad_rubis.API import MadRubis
from hearts.strategies.moon.API import MoonStrategy, _moon_options
from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX
from hearts.strategies.rubis_v1_5.API import RubisV15
from hearts.strategies.rubis_v1_6.API import RubisV16
from tests.test_rubis_v1_6 import gift_to_third_seat, last_seat, position, several_hearts
from tests.test_e04_opponents import make_deal


SMALL = dict(samples=8, rollouts=2, incoming_samples=3, allocations_per_incoming=3)


def singleton_heart():
    return position(251, 4, [], [0, 10, 5, 3, 8, 4, 7, 9, 20, 18, 24, 14,
                                 19, 17, 22, 13, 12, 11, 2])


def guarded_singleton():
    # The default B2 guard is inactive while we hold the queen of spades.
    obs = singleton_heart()
    hand = tuple(CARDS[48] if c == CARDS[49] else c for c in obs.hand)
    return replace(obs, hand=hand, legal_cards=hand)


class VariantTests(unittest.TestCase):
    def test_factories_and_parameters(self):
        self.assertEqual(set(V16_VARIANTS), {"mad_rubis", "anti_moon_rubis", "moon", "greedy_rubis"})
        for name in V16_VARIANTS:
            self.assertIsInstance(strategy_factory(name)(seed=1), RubisV16)
        for bonus in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                AntiMoonRubis(bonus=bonus)
        for theta in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                MadRubis(theta=theta)

    def test_moon_restores_defence(self):
        obs = last_seat()
        base, moon = RubisV16(4, **SMALL), MoonStrategy(4, **SMALL)
        self.assertIs(base.passing.risk, moon.passing.risk)
        self.assertEqual(moon.choose_play(obs), base.choose_play(obs))
        self.assertEqual(moon.last_scores, base.last_scores)
        self.assertEqual(moon.last_scores[0].break_probability, 1)

    def test_greedy_drops_residual(self):
        greedy = GreedyRubis(4, **SMALL)
        greedy.choose_play(last_seat())
        self.assertTrue(all(s.remaining_risk == 0 for s in greedy.last_scores))
        self.assertEqual(greedy.last_scores[0].any_heart_probability, 1)

    def test_greedy_rewards_a_third_seat_only_among_minima(self):
        bot = strategy_factory("greedy_rubis")(seed=42)
        obs = gift_to_third_seat()
        with patch.object(bot._rng, "choice", wraps=bot._rng.choice) as choice:
            chosen = bot.choose_play(obs)
        choice.assert_called_once()
        self.assertEqual([CARD_INDEX[s.card] for s in choice.call_args.args[0]],
                         [31, 32, 36, 37, 38])
        self.assertEqual(chosen, bot.last_scores[0].card)
        self.assertEqual({s.loss for s in bot.last_scores}, {-4, 0})
        for score in bot.last_scores:
            self.assertEqual(score.any_heart_probability, 0)
            self.assertEqual(score.loss, -4 * score.break_probability)

    def test_greedy_tie_can_discard_the_only_ace_without_b2(self):
        obs = guarded_singleton()
        self.assertNotEqual(RubisV16(42).choose_play(obs), CARDS[38])
        bot = GreedyRubis(42)
        with patch.object(bot._rng, "choice") as choice:
            choice.side_effect = lambda tied: next(s for s in tied if s.card == CARDS[38])
            self.assertEqual(bot.choose_play(obs), CARDS[38])
        self.assertEqual(len(choice.call_args.args[0]), len(obs.legal_cards))
        self.assertTrue(all(s.loss == s.current_risk == 0 for s in bot.last_scores))

    def test_greedy_shares_passing_and_rollouts_but_skips_remaining_value(self):
        obs = make_deal().get_observation(0)
        base, greedy = RubisV16(42, **SMALL), GreedyRubis(42, **SMALL)
        self.assertEqual(base.choose_pass(obs), greedy.choose_pass(obs))
        for obs in (several_hearts(), singleton_heart()):
            base, greedy = RubisV16(42), GreedyRubis(42)
            base.choose_play(obs)
            ref = {s.card: s for s in base.last_scores}
            self.assertEqual(greedy.playing.rollouts, 16)
            greedy.playing.risk = Mock()
            greedy.choose_play(obs)
            greedy.playing.risk.estimate.assert_not_called()
            for score in greedy.last_scores:
                self.assertEqual(score.trick_risks, ref[score.card].trick_risks)
                self.assertEqual(score.remaining_risk, 0)
                self.assertEqual(score.loss, score.current_risk
                                 - 4 * getattr(ref[score.card], "break_probability", 0))

    def test_mad_zero_matches_both_sealed_defences(self):
        factory = strategy_factory("mad_rubis")
        self.assertEqual(factory().theta, 2 / 13)
        passing = make_deal().get_observation(0)
        base, quiet = RubisV16(2, **SMALL), factory(2, theta=0, **SMALL)
        self.assertEqual(quiet.choose_pass(passing), base.choose_pass(passing))
        self.assertEqual(quiet._rng.getstate(), base._rng.getstate())

        for obs in (gift_to_third_seat(), guarded_singleton()):
            base, quiet = RubisV16(42), factory(42, theta=0)
            expected = base.choose_play(obs)
            self.assertNotEqual(expected, RubisV16(42, own_only=True).choose_play(obs))
            self.assertEqual(quiet.choose_play(obs), expected)
            self.assertEqual(quiet.last_scores, base.last_scores)
            self.assertEqual(quiet._rng.getstate(), base._rng.getstate())

    def test_mad_random_deal_keeps_memory_and_sampling_stream(self):
        mad = MadRubis(17, theta=1, **SMALL)
        state = mad._rng.getstate()
        mad.noise = Mock(wraps=mad.noise)
        deal = make_deal(strategies=[mad] + [strategy_factory("random")(i) for i in range(3)])
        hand = deal.get_observation(0).hand
        deal.pass_cards()
        mad.noise.sample.assert_called_once_with(hand, 3)
        sent = next(p for p in deal.state.passing if p.sender == 0)
        deal.start_play()
        deal.run()
        self.assertEqual(mad.noise.random.call_count, 14)
        self.assertEqual(mad.noise.choice.call_count, 13)
        self.assertEqual(mad._rng.getstate(), state)
        self.assertFalse(mad.last_scores)
        for card in sent.cards:
            self.assertEqual(abs(mad.memory.card_locations[CARD_INDEX[card]]), sent.receiver + 1)

    def test_mad_draws_again_after_random_pass(self):
        mad = MadRubis(17, **SMALL)
        mad.noise = Mock(wraps=mad.noise)
        mad.noise.random.side_effect = [0.0, mad.theta]
        deal = make_deal(strategies=[mad] + [strategy_factory("random")(i) for i in range(3)])
        deal.pass_cards()
        mad.noise.sample.assert_called_once()
        deal.start_play()
        while deal.state.current_seat != 0:
            deal.play_next()
        obs = deal.get_observation(0)
        self.assertEqual(mad.choose_play(obs), RubisV16(17, **SMALL).choose_play(obs))
        mad.noise.choice.assert_not_called()


class MoonTests(unittest.TestCase):
    def test_locked_passes_match_independent_ranking_and_sampling(self):
        for number in (1, 2, 3):
            with self.subTest(number=number):
                obs = make_deal(1 + number, number).get_observation(0)
                base = RubisV16(42, **SMALL)
                moon = strategy_factory("moon")(seed=42, **SMALL)
                seed = Random(42).getrandbits(64)
                original = base.passing.evaluate(obs, seed)
                expected = {
                    s.cards: s.hearts + 13 * s.pig + 0.25 * s.void - s.opening
                    for s in original if all(c.rank <= 11 for c in s.cards)
                }
                ranked = moon.passing.evaluate(obs, seed)
                self.assertCountEqual([s.cards for s in ranked], expected.keys())
                self.assertEqual([s.loss for s in ranked], sorted(expected.values(), reverse=True))
                for score in ranked:
                    self.assertEqual(score.loss, expected[score.cards])
                self.assertEqual(moon.choose_pass(obs), ranked[0].cards)
                base.choose_pass(obs)
                self.assertEqual(base._rng.getstate(), moon._rng.getstate())

    def test_previously_passed_heart_ace_is_locked(self):
        obs = make_deal(8).get_observation(0)
        moon = strategy_factory("moon")(seed=42)
        self.assertIn(CARDS[38], obs.hand)
        self.assertEqual(moon.choose_pass(obs), (CARDS[14], CARDS[39], CARDS[48]))

    def test_minimal_minor_queen_exception_on_all_short_hands(self):
        high = [i for i, c in enumerate(CARDS) if c.rank >= 12]
        low = [i for i, c in enumerate(CARDS) if c.rank < 12]
        count = 0
        for n in (1, 2):
            for honors in combinations(high, 13 - n):
                for others in combinations(low, n):
                    hand = tuple(sorted(honors + others))
                    choices = _moon_options(hand)
                    extra = set(hand) & {10, 23}
                    expected = [tuple(sorted(others + pair))
                                for pair in combinations(sorted(extra), 3 - n)]
                    self.assertTrue(choices)
                    self.assertEqual(choices, expected)
                    count += 1
        self.assertEqual(count, 9400)

    def test_queen_exception_on_fast_and_detailed_paths(self):
        obs = make_deal().get_observation(0)
        high = tuple(c for c in CARDS if c.rank >= 12)
        bot = MoonStrategy(42, **SMALL)
        for hand, count in ((high + (CARDS[0],), 1), (high[:-1] + (CARDS[0], CARDS[1]), 2)):
            state = replace(obs, hand=hand)
            ranked = bot.passing.evaluate(state, 3)
            self.assertEqual(bot.passing.choose_pass(state, 3), ranked[0].cards)
            self.assertEqual(len(ranked), count)

    def test_pass_ties_and_nonstandard_rule_name(self):
        obs = make_deal().get_observation(0)
        moon = MoonStrategy(42, **SMALL)
        low = [c for c in obs.hand if c.rank <= 11]
        first = tuple(sorted(low, key=CARD_INDEX.__getitem__)[:3])
        ties = np.ones(len(list(combinations(low, 3))))
        with patch.object(moon.passing, "losses", return_value=ties):
            self.assertEqual(moon.passing.choose_pass(obs, 3), first)
        renamed = replace(obs, public=replace(obs.public, ruleset=RuleSet(name="renamed")))
        best = moon.passing.evaluate(renamed, 3)[0]
        self.assertEqual(moon.passing.choose_pass(renamed, 3), best.cards)
        self.assertEqual(moon.passing.choose_pass(obs, 3), best.cards)

    def test_attacks_with_no_points_or_own_queen_even_on_a_new_deal(self):
        own = position(10996613531645288682, 4, [],
                       [0, 11, 12, 9, 25, 20, 19, 24, 6, 5, 7, 8, 39, 42, 46, 51,
                        43, 40, 41, 49, 21, 22, 16, 17, 23, 15, 13])
        for obs in (singleton_heart(), own):
            moon = MoonStrategy(42, **SMALL)
            moon.choose_play(gift_to_third_seat())
            base = RubisV15(42, **SMALL)
            base._rng.setstate(moon._rng.getstate())
            base.choose_play(obs)
            expected = tuple(sorted(base.last_scores, key=lambda s: s.loss, reverse=True))
            self.assertEqual(moon.choose_play(obs), expected[0].card)
            self.assertEqual(moon.last_scores, expected)

    def test_opponent_heart_or_queen_immediately_restores_v16(self):
        prefix = [0, 12, 1, 5, 15, 22, 24, 18, 13, 21, 23, 20, 19, 35, 14, 25, 9, 16, 6, 8,
                  4, 49, 45]
        for obs in (position(15, 4, [], prefix), position(15, 4, [], [*prefix, 7]),
                    gift_to_third_seat()):
            base, moon = RubisV16(42, **SMALL), MoonStrategy(42, **SMALL)
            self.assertEqual(moon.choose_play(obs), base.choose_play(obs))
            self.assertEqual(moon.last_scores, base.last_scores)
            self.assertEqual(moon._rng.getstate(), base._rng.getstate())


class AntiMoonTests(unittest.TestCase):
    def test_before_first_points_keep_even_an_eight_or_a_singleton(self):
        low = position(285, 4, [], [0, 11, 8, 12, 45, 46, 44, 40, 24, 15, 22, 18,
                                    19, 16, 13, 20, 25, 21, 3, 14, 47, 48, 50, 39,
                                    2, 4, 43, 9, 5, 10, 1])
        for obs, original, replacement in ((low, 32, 31), (singleton_heart(), 38, 49)):
            bot = AntiMoonRubis(42)
            base = RubisV15(42)
            self.assertEqual(base.choose_play(obs), CARDS[original])
            self.assertEqual(bot.choose_play(obs), CARDS[replacement])
            self.assertCountEqual(bot.last_scores, base.last_scores)

    def test_queen_alone_splits_points_and_next_action_is_pure_avoidance(self):
        prefix = [0, 12, 1, 5, 15, 22, 24, 18, 13, 21, 23, 20,
                  19, 35, 14, 25, 9, 16, 6, 8, 4, 49, 45]
        obs = position(15, 4, [], prefix)
        bot = strategy_factory("anti_moon_rubis")(seed=42)
        base = RubisV15(42)
        self.assertEqual(base.choose_play(obs), CARDS[3])
        self.assertEqual(bot.choose_play(obs), CARDS[7])
        take, *avoid = bot.last_scores
        self.assertEqual((take.bonus, take.current_risk, take.any_heart_probability), (13, 13, 0))
        self.assertEqual(take.break_probability, 1)
        self.assertAlmostEqual(take.loss, take.remaining_risk)
        self.assertTrue(all(s.break_probability == 0 for s in avoid))

        after = position(15, 4, [], [*prefix, 7])
        self.assertEqual(after.seat, obs.seat)
        self.assertEqual(bot.choose_play(after), base.choose_play(after))
        self.assertEqual(bot.last_scores, base.last_scores)
        self.assertEqual(bot._rng.getstate(), base._rng.getstate())

    def test_queen_and_hearts_count_once_for_any_other_winner(self):
        obs = gift_to_third_seat()
        outcomes = [(0, 0, 1), (0, 2, 1), (1, 1, 1), (0, 0, 0)]
        with patch("hearts.strategies.anti_moon_rubis.API.finish_trick", side_effect=outcomes):
            _, own, split = _point_risks(obs, obs.legal_cards[0], range(4), collector=1)
        self.assertEqual(own, 0)
        self.assertEqual(split, 0.5)

    def test_certain_third_seat_split_releases_highest_heart(self):
        bot = AntiMoonRubis(42)
        self.assertEqual(bot.choose_play(gift_to_third_seat()), CARDS[38])
        best = bot.last_scores[0]
        self.assertEqual((best.any_heart_probability, best.break_probability), (0, 1))
        self.assertAlmostEqual(best.loss, best.remaining_risk - 13)

    def test_no_guard_when_own_or_two_opponents_have_scored(self):
        own = position(10996613531645288682, 4, [],
                       [0, 11, 12, 9, 25, 20, 19, 24, 6, 5, 7, 8, 39, 42, 46, 51,
                        43, 40, 41, 49, 21, 22, 16, 17, 23, 15, 13])
        split = position(3, 4, [],
                         [0, 12, 4, 2, 19, 21, 20, 24, 14, 23, 16, 17, 45, 39, 46, 40,
                          43, 47, 48, 51, 41, 49, 42, 50, 15, 33, 10, 25, 5, 9, 7, 28,
                          44, 32, 26, 29, 27, 37, 31, 36, 3, 34, 8, 6, 11, 22, 1])
        for obs in (own, split):
            bot, base = AntiMoonRubis(42), RubisV15(42)
            self.assertEqual(bot.choose_play(obs), base.choose_play(obs))
            self.assertEqual(bot.last_scores, base.last_scores)

    def test_unchanged_passing_and_rollouts_with_split_reward(self):
        obs = make_deal().get_observation(0)
        base, anti = RubisV16(42, **SMALL), AntiMoonRubis(42, **SMALL)
        self.assertEqual(base.choose_pass(obs), anti.choose_pass(obs))
        base, anti = RubisV16(42), AntiMoonRubis(42)
        obs = several_hearts()
        base.choose_play(obs)
        anti.choose_play(obs)
        ref = {s.card: s for s in base.last_scores}
        for s in anti.last_scores:
            self.assertEqual(s.trick_risks, ref[s.card].trick_risks)
            self.assertEqual(s.remaining_risk, ref[s.card].remaining_risk)
            self.assertAlmostEqual(s.loss, ref[s.card].loss - 9 * ref[s.card].break_probability)
        self.assertEqual(anti._rng.getstate(), base._rng.getstate())
