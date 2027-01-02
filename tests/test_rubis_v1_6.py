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
    from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX, DealMemory
    from hearts.strategies.rubis_v1_5.API import RubisV15
    from hearts.strategies.rubis_v1_6.API import (
        DefenceScore, DiscardScore, RubisV16, _discard_order, _keep_high_heart,
        defended_risks, lone_collector,
    )
    from hearts.strategies.rubis_v1_6.certainty import guaranteed_split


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


def gift_to_third_seat():
    # 3-05-WRRR-1 vs V1.5. Seat 1 has the queen and seat 0's spade ace wins.
    return position(797045992170483846, 5,
                    [[0, 18, 22], [19, 30, 33], [23, 24, 36], [21, 25, 51]],
                    [0, 4, 9, 11, 25, 17, 19, 23, 3, 6, 49, 2, 42, 43, 40, 46, 51, 44, 50])


def several_hearts():
    # 1-12-RWWW-2, trick nine. Playing a high heart cannot win exactly one heart.
    return position(3303776871643413945, 12, [],
                    [0, 5, 12, 11, 40, 41, 42, 44, 14, 17, 15, 20, 16, 18, 23, 25,
                     43, 45, 37, 46, 30, 28, 27, 29, 47, 48, 50, 21, 39, 3, 49, 33, 34, 19])


def four_hearts():
    # Original 2-10-WRRR-3 prefix. Last to follow 6, 3, 4 of hearts.
    return position(18204669935699900075, 10,
                    [[7, 10, 24], [0, 20, 51], [9, 18, 25], [50, 49, 34]],
                    [0, 12, 8, 11, 25, 17, 24, 22, 6, 1, 5, 4, 46, 50, 48, 51,
                     15, 13, 49, 23, 43, 47, 41, 42, 20, 18, 40, 19, 16, 37, 36, 21, 30, 27, 28])


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class RubisV16Tests(unittest.TestCase):
    def test_before_queen_low_hearts_are_not_protected(self):
        obs = position(15388772187237821287, 3,
                       [[34, 35, 36], [6, 11, 49], [40, 33, 31], [7, 12, 32]],
                       [0, 11, 9, 12, 4, 2, 10])
        agent, control = RubisV16(42), RubisV16(42, keep_max=False)
        self.assertEqual(control.choose_play(obs), CARDS[33])
        self.assertEqual(control.last_scores[1].card, CARDS[21])
        self.assertEqual(agent.choose_play(obs), CARDS[33])
        self.assertEqual(agent.last_scores[0].gift_probability, 1)
        self.assertAlmostEqual(agent.last_scores[0].loss, control.last_scores[0].loss - 0.5)
        self.assertEqual({s.card for s in agent.last_scores}, set(obs.legal_cards))
        historical = _keep_high_heart(obs, control.last_scores, early_ak=False)
        self.assertEqual(historical[0].card, CARDS[31])
        self.assertEqual(agent._rng.getstate(), control._rng.getstate())

    def test_early_ak_guard_and_switch_on_visible_queen(self):
        obs = position(15388772187237821287, 3,
                       [[34, 35, 36], [6, 11, 49], [40, 33, 31], [7, 12, 32]],
                       [0, 11, 9, 12, 4, 2, 10])
        control = RubisV15(42)
        control.choose_play(obs)
        trick = obs.public.tricks[-1]
        queen = replace(trick, plays=(*trick.plays[:-1], replace(trick.plays[-1], card=CARDS[49])))
        visible = replace(obs, public=replace(obs.public, tricks=(*obs.public.tricks[:-1], queen)))
        # Supply a fixed ranking to isolate the guard from the risk table.
        for state, order, expected in (
            (obs, (38, 21, 37, 29), 38),
            (obs, (37, 21, 38, 29), 38),
            (obs, (37, 21, 35, 29), 35),
            (obs, (38, 21, 36, 29), 36),
            (obs, (36, 21, 35, 29), 36),
            (obs, (35, 38, 37, 29), 35),
            (obs, (21, 38, 37, 29), 21),
            (visible, (38, 21, 37, 29), 37),
            (visible, (36, 21, 35, 29), 35),
        ):
            with self.subTest(order=order, expected=expected):
                scores = tuple(replace(s, card=CARDS[i])
                               for s, i in zip(control.last_scores, order))
                ranked = _keep_high_heart(state, scores)
                self.assertEqual(ranked[0].card, CARDS[expected])
                self.assertCountEqual(ranked, scores)

    def test_keep_ace_before_queen_and_jack_on_queen_trick(self):
        before = position(9133421328763186338, 9,
                          [[33, 32, 8], [0, 18, 51], [11, 30, 35], [10, 25, 50]],
                          [0, 12, 10, 8, 11, 7, 3, 9, 19, 17, 21, 18, 47, 46, 42, 50,
                           44, 41, 51, 40, 24, 13, 23, 20, 14, 34, 15, 5, 45, 4, 43])
        during = position(5377188151569002465, 3,
                          [[49, 25, 20], [10, 12, 21], [51, 50, 38], [7, 17, 24]],
                          [0, 12, 9, 7, 43, 40, 42, 41, 10, 5, 6, 11, 39, 44, 50, 48,
                           15, 24, 23, 21, 17, 16, 13, 51, 14, 18, 8, 4, 20, 31, 38, 19,
                           47, 45, 33, 3, 22, 2, 32, 36, 49, 46, 29])
        for obs, original, expected in ((before, 38, 35), (during, 35, 30)):
            with self.subTest(original=original):
                self.assertIsNone(lone_collector(obs))
                self.assertEqual(RubisV16(42, own_only=True).choose_play(obs), CARDS[original])
                agent = strategy_factory("rubis_v1_6")(42)
                self.assertEqual(agent.choose_play(obs), CARDS[expected])
                self.assertNotIsInstance(agent.last_scores[0], DefenceScore)

    def test_queen_in_hand_bypasses_guard_but_settled_queen_protects_singleton(self):
        before = position(251, 4, [], [0, 10, 5, 3, 8, 4, 7, 9, 20, 18, 24, 14,
                                       19, 17, 22, 13, 12, 11, 2])
        after = position(174, 4, [], [0, 5, 1, 8, 7, 6, 4, 2, 51, 50, 44, 43, 46, 49,
                                      39, 48, 47, 45, 26, 41, 36, 33, 27, 32, 9, 10, 11,
                                      12, 16, 23, 24, 22, 30, 18, 31, 35, 3, 29, 19])
        for obs, heart, other in ((before, 38, 49), (after, 37, 42)):
            with self.subTest(heart=heart):
                control = RubisV16(42, keep_max=False)
                self.assertEqual(control.choose_play(obs), CARDS[heart])
                self.assertEqual(control.last_scores[1].card, CARDS[other])
                agent = RubisV16(42)
                self.assertEqual(agent.choose_play(obs), CARDS[heart if obs is before else other])
                if obs is before:
                    self.assertEqual(agent.last_scores, control.last_scores)

    def test_no_guard_after_own_points_or_a_split(self):
        own = position(10996613531645288682, 4, [],
                       [0, 11, 12, 9, 25, 20, 19, 24, 6, 5, 7, 8, 39, 42, 46, 51,
                        43, 40, 41, 49, 21, 22, 16, 17, 23, 15, 13])
        split = position(3, 4, [],
                         [0, 12, 4, 2, 19, 21, 20, 24, 14, 23, 16, 17, 45, 39, 46, 40,
                          43, 47, 48, 51, 41, 49, 42, 50, 15, 33, 10, 25, 5, 9, 7, 28,
                          44, 32, 26, 29, 27, 37, 31, 36, 3, 34, 8, 6, 11, 22, 1])
        for obs, top in ((own, 32), (split, 35)):
            with self.subTest(top=top):
                self.assertEqual(RubisV16(42).choose_play(obs), CARDS[top])
                self.assertEqual(RubisV15(42).choose_play(obs), CARDS[top])

    def test_last_heart_is_played_when_forced(self):
        obs = position(112, 4, [],
                       [0, 2, 12, 7, 42, 43, 41, 50, 15, 17, 25, 24, 8, 3, 4, 6,
                        1, 11, 9, 10, 20, 22, 21, 23, 34, 26, 28, 38, 49, 32, 46, 47,
                        51, 31, 39, 13, 48, 37, 14, 18, 40, 27, 5, 19, 44, 29, 36, 30,
                        45, 35, 16])
        agent = RubisV16(42)
        self.assertEqual(agent.choose_play(obs), CARDS[33])
        self.assertEqual(agent.last_scores, ())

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

    def test_positive_tricks_count_once_for_any_non_collector(self):
        obs = last_seat()
        outcomes = [(3, h, 0) for h in range(5)] + [(0, 1, 0), (1, 4, 0), (2, 1, 0), (1, 0, 0)]
        with patch("hearts.strategies.rubis_v1_6.API.finish_trick", side_effect=outcomes) as run:
            risks, own, split = defended_risks(obs, CARDS[3], [None]*9, lone_collector(obs))
        self.assertEqual(run.call_count, 9)
        self.assertEqual(own, 4/9)
        self.assertEqual(split, 6/9)
        self.assertEqual(risks[3].win_probability, 5/9)
        self.assertEqual(risks[3].hearts, 10/9)

    def test_void_last_seat_can_break_without_winning(self):
        obs = gift_to_third_seat()
        self.assertEqual(lone_collector(obs), 1)
        old, new = RubisV16(42, own_only=True), RubisV16(42)
        self.assertEqual(old.choose_play(obs), CARDS[7])
        self.assertEqual(new.choose_play(obs), CARDS[38])
        self.assertEqual(old._rng.getstate(), new._rng.getstate())
        original = {s.card: s for s in old.last_scores}
        for score in new.last_scores:
            heart = 26 <= CARD_INDEX[score.card] < 39
            self.assertEqual(score.current_risk, 0)
            self.assertEqual(score.any_heart_probability, 0)
            self.assertEqual(score.break_probability, float(heart))
            self.assertEqual(score.loss, original[score.card].loss - 4*heart)

    def test_keep_the_highest_even_when_it_is_only_an_eight(self):
        obs = position(12412201504547477784, 8, [],
                       [0, 4, 9, 11, 2, 7, 1, 3, 5, 42, 18, 8, 19, 17, 15, 23,
                        20, 16, 21, 25, 14, 46, 49, 13, 22, 43, 10])
        self.assertEqual(lone_collector(obs), 3)
        agent, control = strategy_factory("rubis_v1_6")(42), RubisV16(42, keep_max=False)
        self.assertEqual(control.choose_play(obs), CARDS[32])
        self.assertEqual(RubisV16(42, own_only=True).choose_play(obs), CARDS[32])
        self.assertEqual(agent.choose_play(obs), CARDS[31])
        self.assertEqual(agent.last_scores[0].card, CARDS[31])
        self.assertCountEqual(agent.last_scores, control.last_scores)
        self.assertEqual(agent._rng.getstate(), control._rng.getstate())
        self.assertTrue(all(s.break_probability == 0 for s in agent.last_scores))

    def test_second_seat_releases_king_only_on_unanimous_split(self):
        # 1-11-WRWR-0. The collector's club ten can still hold up.
        obs = position(17517452013579390562, 11,
                       [[34, 33, 25], [22, 24, 51], [50, 35, 23], [10, 21, 49]],
                       [0, 4, 6, 7, 1, 3, 10, 5, 16, 17, 19, 15, 22, 23, 21, 25,
                        39, 43, 45, 40, 48, 41, 47, 51, 44, 50, 49, 42, 8])
        self.assertEqual(lone_collector(obs), 0)
        for seed in (0, 2):
            with self.subTest(seed=seed):
                agent = RubisV16(seed, samples=16, rollouts=1)
                control = RubisV16(seed, samples=16, rollouts=1, keep_max=False)
                self.assertEqual(control.choose_play(obs), CARDS[37])
                # If B2 keeps the king, diamond seven beats the actual heart seven.
                self.assertEqual(agent.choose_play(obs), CARDS[37 if seed == 0 else 18])
                self.assertEqual(agent.last_scores[0].break_probability, float(seed == 0))
                self.assertCountEqual(agent.last_scores, control.last_scores)
                self.assertEqual(agent._rng.getstate(), control._rng.getstate())

    def test_before_queen_one_collector_win_out_of_sixteen_keeps_ace(self):
        # Seat 0 won the first heart and leads diamond three. Seat 1 is void.
        obs = position(13380371579735161705, 11,
                       [[21, 49, 51], [10, 11, 23], [17, 19, 24], [50, 35, 27]],
                       [0, 8, 4, 6, 24, 35, 21, 23, 14])
        for seed, wins, expected in ((0, 0, 38), (42, 1, 36)):
            with self.subTest(seed=seed):
                agent = RubisV16(seed)
                self.assertEqual(agent.choose_play(obs), CARDS[expected])
                ace = next(s for s in agent.last_scores if s.card == CARDS[38])
                self.assertEqual(ace, min(agent.last_scores,
                                          key=lambda s: s.current_risk + s.remaining_risk))
                self.assertEqual(ace.trick_risks[0].win_probability, wins / 16)
                self.assertAlmostEqual(agent.last_scores[0].gift_probability, 1 - wins / 16)

    def test_actual_b2_heart_competes_without_spade_override(self):
        obs = position(15388772187237821287, 3,
                       [[34, 35, 36], [6, 11, 49], [40, 33, 31], [7, 12, 32]],
                       [0, 11, 9, 12, 4, 2, 10])
        control = RubisV15(42)
        control.choose_play(obs)
        template = control.last_scores[0]
        for spade in (50, 51):
            for cost, expected in ((1.6, spade), (1.4, 33)):
                scores = tuple(replace(template, card=CARDS[i], remaining_hearts=value,
                                       remaining_pig=0) for i, value in
                               ((38, 0.1), (spade, 1.0), (33, cost), (26, 2.0)))
                ranked = _discard_order(obs, scores, set(), early=True)
                self.assertEqual(ranked[0].card, CARDS[expected])
                rewarded = [s.card for s in ranked if isinstance(s, DiscardScore)]
                self.assertEqual(rewarded, [CARDS[33]])
                self.assertEqual(_discard_order(obs, scores, set(), early=False)[0].card,
                                 CARDS[spade])
        self.assertEqual(_discard_order(obs, scores[:2], set(), early=True)[0].card, CARDS[51])

    def test_certain_cover_beats_cheaper_predictions_after_queen(self):
        # 3-01-RWWW-0. Three fourths of the rollouts cover the ten without us.
        obs = position(6064425089901350870, 1,
                       [[0, 10, 50], [32, 12, 8], [51, 49, 34], [9, 30, 26]],
                       [0, 12, 1, 9, 40, 46, 42, 44, 13, 18, 17, 25, 43, 47, 45, 41,
                        15, 14, 10, 23, 16, 19, 4, 7, 49, 33, 48, 32, 34])
        old, new = RubisV16(42, keep_max=False), RubisV16(42)
        self.assertEqual(old.choose_play(obs), CARDS[31])
        self.assertEqual(old.last_scores[0].break_probability, 0.75)
        self.assertEqual(new.choose_play(obs), CARDS[37])
        self.assertCountEqual(old.last_scores, new.last_scores)
        self.assertEqual(old._rng.getstate(), new._rng.getstate())
        self.assertFalse(guaranteed_split(obs, new.memory, CARDS[31], 3))
        self.assertTrue(guaranteed_split(obs, new.memory, CARDS[37], 3))

    def test_forced_follow_and_scoreless_continuation(self):
        obs = last_seat()
        trick = TrickRecord(0, (CardPlay(0, CARDS[8]),))
        obs = replace(obs, seat=1, public=replace(obs.public, tricks=(trick,)))
        memory = DealMemory()
        memory.remaining_counts = [1, 2, 2, 2]
        memory.possible_owners = [0] * 52
        for seat, cards in enumerate(((13,), (28, 14), (9, 15), (11, 16))):
            for i in cards:
                memory.possible_owners[i] = 1 << seat
        # Collector 2 can follow jack but seat 3 must follow king.
        self.assertTrue(guaranteed_split(obs, memory, CARDS[28], 2))
        self.assertFalse(guaranteed_split(obs, memory, CARDS[14], 2))
        self.assertFalse(guaranteed_split(obs, memory, CARDS[28], 3))
        # Once the king can move to seat 0, seat 3 can discard instead.
        memory.possible_owners[11] |= 1 << 0
        self.assertTrue(guaranteed_split(obs, memory, CARDS[28], 2))
        memory.possible_owners[13] |= 1 << 3
        self.assertFalse(guaranteed_split(obs, memory, CARDS[28], 2))
        # With only hearts in seat 3, a non-heart discard can force a split.
        for i in (11, 16):
            memory.possible_owners[i] = 0
        memory.possible_owners[13] = 1
        memory.possible_owners[30] = memory.possible_owners[31] = 1 << 3
        self.assertTrue(guaranteed_split(obs, memory, CARDS[14], 0))

    def test_third_seat_still_discards_high_when_collector_already_lost(self):
        obs = position(9349662112848414308, 10,
                       [[8, 23, 25], [12, 32, 34], [10, 33, 38], [51, 31, 30]],
                       [0, 9, 10, 3, 14, 21, 20, 24, 12, 7, 6, 8, 42, 50, 43, 47,
                        4, 51, 2, 11, 46, 45, 40, 25, 13, 49, 16, 15, 22, 17, 36, 38, 19, 23])
        self.assertEqual(lone_collector(obs), 2)
        agent = RubisV16(42)
        self.assertEqual(agent.choose_play(obs), CARDS[35])
        self.assertEqual(agent.last_scores[0].break_probability, 1)

    @unittest.skipUnless(find_spec("scipy"), "historical replay requires SciPy")
    def test_historical_b21_collector_must_beat_all_forced_replies(self):
        from hearts.strategies.rubis_v1_6.experiments.check_b21 import _collector_can_win

        # Two cards left. Seat 2 can beat the ten with the jack, but 3 must follow king.
        obs = last_seat()
        trick = TrickRecord(0, (CardPlay(0, CARDS[8]),))
        obs = replace(obs, seat=1, public=replace(obs.public, tricks=(trick,)))
        memory = DealMemory()
        memory.remaining_counts = [1, 2, 2, 2]
        memory.possible_owners = [0] * 52
        for seat, cards in enumerate(((13,), (28, 38), (9, 14), (11, 15))):
            for card in cards:
                memory.possible_owners[card] = 1 << seat
        self.assertFalse(_collector_can_win(obs, memory, 2))
        self.assertTrue(_collector_can_win(obs, memory, 3))
        # If the king might instead be with seat 0, seat 3 could be void.
        memory.possible_owners[11] |= 1 << 0
        self.assertFalse(_collector_can_win(obs, memory, 2))
        memory.possible_owners[13] |= 1 << 3
        self.assertTrue(_collector_can_win(obs, memory, 2))

    def test_keep_max_does_not_switch_from_a_non_heart(self):
        obs = position(17517452013579390562, 11,
                       [[34, 33, 25], [51, 37, 4], [6, 20, 23], [49, 32, 21]],
                       [0, 24, 5, 10, 13, 15, 14, 17, 25, 19, 23, 22, 2, 1, 3, 49,
                        45, 40, 47, 51, 4, 6, 31])
        self.assertEqual(lone_collector(obs), 0)
        self.assertEqual(RubisV16(42).choose_play(obs), CARDS[50])

    def test_do_not_pay_to_win_when_another_seat_already_breaks(self):
        # 1-07-RWWW-0. Seat 3 has already beaten the collector's heart three.
        obs = position(16829437662619343503, 7,
                       [[20, 23, 34], [50, 49, 38], [51, 32, 8], [37, 36, 12]],
                       [0, 7, 10, 9, 15, 22, 19, 23, 41, 44, 45, 48, 43, 42, 50, 51,
                        21, 13, 20, 18, 4, 5, 2, 49, 11, 6, 33, 8, 27, 26, 29])
        old, new = RubisV16(42, own_only=True), RubisV16(42)
        self.assertEqual(old.choose_play(obs), CARDS[32])
        self.assertEqual(new.choose_play(obs), CARDS[28])
        self.assertEqual(new.last_scores[0].current_risk, 0)
        self.assertEqual(new.last_scores[1].current_risk, 4)
        self.assertTrue(all(s.break_probability == 1 for s in new.last_scores))

    def test_fourth_seat_changes_choice_and_reuses_draws(self):
        obs = last_seat()
        old = RubisV15(seed=42)
        new = strategy_factory("rubis_v1_6")(seed=42)
        self.assertEqual(old.choose_play(obs), CARDS[1])
        with patch("hearts.strategies.rubis_v1_6.API.world", side_effect=AssertionError):
            self.assertEqual(new.choose_play(obs), CARDS[3])
        self.assertEqual(new._rng.getstate(), old._rng.getstate())
        winner = new.last_scores[0]
        self.assertEqual(winner.any_heart_probability, 1.)
        self.assertAlmostEqual(winner.loss, winner.remaining_risk-3)
        self.assertEqual(new.last_scores[1].any_heart_probability, 0.)

    def test_more_than_one_heart_can_change_play_without_changing_base_risk(self):
        obs = several_hearts()
        old, new = RubisV15(42), RubisV16(42)
        self.assertEqual(old.choose_play(obs), CARDS[26])
        self.assertEqual(new.choose_play(obs), CARDS[35])
        self.assertEqual(new._rng.getstate(), old._rng.getstate())
        original = {a.card: a for a in old.last_scores}
        self.assertEqual(new.last_scores[0].any_heart_probability, 14/16)
        self.assertEqual(new.last_scores[0].break_probability, 1.)
        for b in new.last_scores:
            a = original[b.card]
            self.assertIsInstance(b, DefenceScore)
            self.assertEqual(a.trick_risks, b.trick_risks)
            self.assertEqual(a.remaining_risk, b.remaining_risk)
            self.assertAlmostEqual(b.loss, a.loss-4*b.break_probability)

    def test_certain_four_hearts_leave_remaining_risk_as_tiebreaker(self):
        obs = four_hearts()
        new = RubisV16(42)
        self.assertEqual(RubisV15(42).choose_play(obs), CARDS[29])
        self.assertEqual(new.choose_play(obs), CARDS[34])
        for score in new.last_scores:
            wins = score.card != CARDS[29]
            self.assertEqual(score.any_heart_probability, float(wins))
            self.assertEqual(score.current_risk, 4*int(wins))
            self.assertAlmostEqual(score.loss, score.remaining_risk)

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
