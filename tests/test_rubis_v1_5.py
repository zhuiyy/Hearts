"""Regression tests for the frozen teacher, information boundaries and snapshot."""

from importlib.util import find_spec
from itertools import combinations
import json
from random import Random
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.strategies import strategy_factory
from hearts.strategies.random.API import RandomStrategy

if find_spec("numpy"):
    import numpy as np
    from hearts.strategies.rubis_v1.API import RubisV1
    from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX, DealMemory
    from hearts.strategies.rubis_v1.passing import _Scenarios
    from hearts.strategies.rubis_v1.sampling import sample_allocations
    from hearts.strategies.rubis_v1_5.API import DEFAULT_DIRECTORY, RubisV15
    from hearts.strategies.rubis_v1_5.passing import FastPassing
    from hearts.strategies.rubis_v1_5.playing import finish_trick, world
    from hearts.strategies.rubis_v1_5.train import collect


def make_deal(number=1):
    players = [Player(PlayerState(i), RandomStrategy(i)) for i in range(4)]
    deal = Deal(players, RuleSet.standard(), 37, number)
    deal.deal_cards()
    return deal


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class RubisV15Tests(unittest.TestCase):
    def test_passing_matches_all_original_scores(self):
        obs = make_deal().get_observation(0)
        risk = RubisV1().passing.risk
        passing = FastPassing(risk, incoming_samples=5, allocations_per_incoming=7)
        original = tuple(sorted(CARD_INDEX[c] for c in obs.hand))
        options = list(combinations(original, 3))
        scenarios = _Scenarios(original, 5, 7, 149)
        reference = [passing._score(original, p, scenarios, obs.public.ruleset).loss for p in options]
        np.testing.assert_allclose(passing.losses(original, options, scenarios), reference, atol=1e-12, rtol=0)
        self.assertEqual(passing.choose_pass(obs, 149), tuple(CARDS[i] for i in options[np.argmin(reference)]))

    def test_visibility_and_sequential_replies(self):
        deal = make_deal()
        deal.pass_cards()
        deal.start_play()
        obs = deal.get_observation(deal.state.current_seat)
        memory = DealMemory()
        memory.update(obs)
        rng = Random(4)
        owners = sample_allocations(memory, obs.seat, 1, rng)[0]
        scenario = world(obs, owners, rng)
        hands, records, _ = scenario
        self.assertEqual(set(records[obs.seat]), set(obs.pass_history))
        for seat, passes in enumerate(records):
            self.assertEqual(len(passes), 2)
            for p in passes:
                self.assertIn(seat, (p.sender, p.receiver))
                self.assertLessEqual(set(p.cards), set(hands[p.receiver]))
        seen = []

        def inspect(agent, private):
            self.assertIs(type(agent), RubisV1)
            self.assertEqual(agent.playing.samples, 256)
            self.assertEqual(private.hand, hands[private.seat])
            self.assertEqual(private.pass_history, records[private.seat])
            trick = private.public.tricks[-1]
            self.assertEqual(trick.next_seat, private.seat)
            self.assertEqual(trick.plays[0].card, obs.legal_cards[0])
            self.assertEqual(private.public.current_seat, private.seat)
            seen.append(len(trick.plays))
            return private.legal_cards[0]

        with patch.object(RubisV1, "choose_play", inspect):
            winner, hearts, pig = finish_trick(obs, obs.legal_cards[0], scenario)
        self.assertTrue(seen)
        self.assertEqual(seen, sorted(set(seen)))
        self.assertIn(winner, range(4))
        self.assertEqual((hearts, pig), (0, 0))
        self.assertEqual(obs.public.tricks[-1].plays, ())

    def test_last_seat_exact_no_replies(self):
        deal = make_deal(4)
        deal.start_play()
        for _ in range(3):
            deal.play_next()
        obs = deal.get_observation(deal.state.current_seat)
        v = RubisV15(7, samples=4, rollouts=2)
        with patch("hearts.strategies.rubis_v1_5.playing.world", side_effect=AssertionError):
            scores = v.playing.evaluate(obs, v.memory, Random(8))
        self.assertEqual(set(obs.legal_cards), {score.card for score in scores})
        for score in scores:
            self.assertEqual(sum(t.win_probability for t in score.trick_risks), 1)
            self.assertEqual(score.current_risk, 0)

    def test_snapshot_and_reproducibility(self):
        info = json.loads((DEFAULT_DIRECTORY / "provenance.json").read_text(encoding="utf-8"))
        self.assertEqual(info["plays"], 52 * info["deals"])
        self.assertEqual(info["observations"], 312 * info["deals"])
        factory = strategy_factory("rubis_v1_5")
        agent = factory(seed=7, samples=8, rollouts=2)
        self.assertIsNot(agent.playing.risk, RubisV1().playing.risk)
        self.assertIsNot(agent.passing.risk, RubisV1().passing.risk)
        with self.assertRaises(ValueError):
            factory(seed=1, samples=1, rollouts=2)
        histories = []
        for _ in range(2):
            players = [Player(PlayerState(i), factory(seed=i, samples=8, rollouts=2,
                                                     incoming_samples=3, allocations_per_incoming=2))
                       for i in range(4)]
            deal = Deal(players, RuleSet.standard(), 314)
            deal.run()
            histories.append(deal.history)
        self.assertEqual(histories[0], histories[1])

    def test_resume_and_config_guard(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            collect(root, 4, 1, chunk_size=4)
            with patch("hearts.strategies.rubis_v1_5.train.ProcessPoolExecutor") as pool:
                manifest = collect(root, 4, 1, chunk_size=4)
                pool.assert_not_called()
                self.assertEqual(manifest["cached"], 4)
                with self.assertRaises(ValueError):
                    collect(root, 4, 1, seed=43, chunk_size=4)
