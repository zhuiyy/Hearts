"""Scoring, rollout identity and real positions on the paired Win7 panel."""

from dataclasses import replace
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from hearts.core.deal import Deal
from hearts.core.passing import Pass
from hearts.core.play import Play
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.core.trick import CardPlay, TrickRecord
from hearts.strategies import strategy_factory
from hearts.strategies.random.API import RandomStrategy

if find_spec("numpy"):
    from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX
    from hearts.strategies.rubis_v1_5.API import RubisV15
    from hearts.strategies.rubis_v1_6.API import RubisV16, DefenceScore, defended_risks, lone_collector


def position(seed, n, passes, cards):
    players = [Player(PlayerState(i), RandomStrategy(i)) for i in range(4)]
    deal = Deal(players, RuleSet.standard(), seed, n)
    deal.deal_cards()
    if passes:
        Pass.execute(deal.state, deal.ruleset, [tuple(CARDS[x] for x in p) for p in passes])
    deal.start_play()
    for c in cards:
        Play.execute(deal.state, deal.ruleset, deal.state.current_seat, CARDS[c])
    return deal.get_observation(deal.state.current_seat)


def last_seat():
    # 4-07-WRWR-0, seventh trick. Club five takes one point and ends the threat.
    return position(7622961354043394851, 7,
                    [[34, 30, 28], [19, 49, 51], [50, 33, 25], [23, 36, 37]],
                    [0, 8, 10, 11, 18, 17, 14, 24, 39, 51, 50, 43,
                     12, 9, 23, 6, 15, 16, 45, 35, 33, 32, 30, 49, 2, 46, 31])


def several_hearts():
    # 1-12-RWWW-2, trick nine. Playing a high heart cannot win exactly one heart.
    return position(3303776871643413945, 12, [],
                    [0, 5, 12, 11, 40, 41, 42, 44, 14, 17, 15, 20, 16, 18, 23, 25,
                     43, 45, 37, 46, 30, 28, 27, 29, 47, 48, 50, 21, 39, 3, 49, 33, 34, 19])


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class RubisV16Tests(unittest.TestCase):
    def test_queen_must_have_settled_and_opponent_must_be_sole_collector(self):
        obs = last_seat()
        self.assertEqual(lone_collector(obs), 0)
        self.assertIsNone(lone_collector(replace(obs, seat=0)))
        tricks = obs.public.tricks
        queen = tricks[-2]
        for history in (tricks[:-2], (*tricks[:-2], replace(queen, winner=None)),
                        (*tricks[:-2], replace(queen, winner=2), tricks[-1])):
            self.assertIsNone(lone_collector(replace(obs, public=replace(obs.public, tricks=history))))
        other = TrickRecord(0, (CardPlay(0, CARDS[26]),), 3)
        self.assertIsNone(lone_collector(replace(obs, public=replace(obs.public, tricks=(*tricks, other)))))
        all_points = TrickRecord(0, tuple(CardPlay(0, CARDS[i]) for i in [49, *range(26, 39)]), 0)
        self.assertIsNone(lone_collector(replace(obs, public=replace(obs.public, tricks=(all_points,)))))

    def test_exactly_one_and_own_win_required(self):
        obs = last_seat()
        outcomes = [(3, 1, 0), (3, 0, 0), (3, 2, 0), (0, 1, 0)]
        with patch("hearts.strategies.rubis_v1_6.API.finish_trick", side_effect=outcomes) as run:
            risks, p = defended_risks(obs, CARDS[3], [None]*4)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(p, .25)
        self.assertEqual(risks[3].win_probability, .75)
        self.assertEqual(risks[3].hearts, .75)

    def test_fourth_seat_changes_choice_and_reuses_draws(self):
        obs = last_seat()
        old = RubisV15(seed=42)
        new = strategy_factory("rubis_v1_6")(seed=42)
        self.assertEqual(old.choose_play(obs), CARDS[1])
        with patch("hearts.strategies.rubis_v1_6.API.world", side_effect=AssertionError):
            self.assertEqual(new.choose_play(obs), CARDS[3])
        self.assertEqual(new._rng.getstate(), old._rng.getstate())
        winner = new.last_scores[0]
        self.assertEqual(winner.one_heart_probability, 1.)
        self.assertAlmostEqual(winner.loss, winner.remaining_risk-1)
        self.assertEqual(new.last_scores[1].one_heart_probability, 0.)

    def test_more_than_one_heart_no_bonus(self):
        obs = several_hearts()
        old, new = RubisV15(42), RubisV16(42)
        self.assertEqual(old.choose_play(obs), new.choose_play(obs))
        self.assertEqual(new._rng.getstate(), old._rng.getstate())
        for a, b in zip(old.last_scores, new.last_scores, strict=True):
            self.assertIsInstance(b, DefenceScore)
            self.assertEqual(b.one_heart_probability, 0.)
            self.assertEqual((a.card, a.trick_risks, a.loss), (b.card, b.trick_risks, b.loss))

    def test_inactive_and_passing_use_frozen_v15(self):
        obs = position(3303776871643413945, 12, [], [0, 5, 12, 11])
        old, new = [cls(18, samples=6, rollouts=2, incoming_samples=3, allocations_per_incoming=3)
                    for cls in (RubisV15, RubisV16)]
        self.assertEqual(old.choose_play(obs), new.choose_play(obs))
        self.assertEqual(old.last_scores, new.last_scores)
        self.assertIs(old.playing.risk, new.playing.risk)
        self.assertIs(old.passing.risk, new.passing.risk)
        self.assertEqual(old._rng.getstate(), new._rng.getstate())
        deal = Deal([Player(PlayerState(i), RandomStrategy(i)) for i in range(4)], RuleSet.standard(), 83)
        deal.deal_cards()
        hand = deal.get_observation(2)
        self.assertEqual(old.choose_pass(hand), new.choose_pass(hand))
        self.assertEqual(old._rng.getstate(), new._rng.getstate())


if __name__ == "__main__":
    unittest.main()
