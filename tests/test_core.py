import json
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from hearts.core.card import Card, Suit, TWO_OF_CLUBS
from hearts.core.deal import Deal
from hearts.core.deck import Deck
from hearts.core.game import Game
from hearts.core.observation import DealPhase
from hearts.core.passing import Pass
from hearts.core.play import Play
from hearts.core.player import Player, PlayerState
from hearts.core.results import SettlementChoice, rank_scores
from hearts.core.rules import GameRules, PassDirection, RuleSet, ShootMoonMode
from hearts.core.trick import Trick, TrickRecord
from hearts.strategies.random import RandomStrategy, create_strategy
from tests.test_rules import moon_tricks


def players(seed=0):
    return tuple(Player(PlayerState(seat), create_strategy(seed + seat)) for seat in range(4))


class RecordingStrategy(RandomStrategy):
    def __init__(self, seed):
        super().__init__(seed)
        self.observations = []
        self.settlements = 0

    def choose_pass(self, observation):
        self.observations.append(observation)
        return super().choose_pass(observation)

    def choose_play(self, observation):
        self.observations.append(observation)
        return super().choose_play(observation)

    def choose_settlement(self, observation):
        self.observations.append(observation)
        self.settlements += 1
        return SettlementChoice.ADD_TO_OTHERS


class CoreTests(TestCase):
    def setUp(self):
        self.rules = RuleSet.standard()

    def test_cards_deck_and_reproducible_dealing(self):
        deck = Deck.standard()
        cards = tuple(deck.draw() for _ in range(52))
        self.assertEqual(len(set(cards)), 52)
        self.assertEqual(len(deck), 0)
        with self.assertRaises(FrozenInstanceError):
            cards[0].rank = 2
        with self.assertRaises(ValueError):
            Card(Suit.CLUBS, 15)
        first = Deal(players(), self.rules, 15)
        second = Deal(players(100), self.rules, 15)
        first.deal_cards()
        second.deal_cards()
        hands = tuple(p.hand.snapshot() for p in first.state.players)
        self.assertEqual(hands, tuple(p.hand.snapshot() for p in second.state.players))
        self.assertEqual(tuple(map(len, hands)), (13,) * 4)
        self.assertEqual(set(card for hand in hands for card in hand), set(cards))

    def test_passing_directions_and_invalid_pass_is_atomic(self):
        for number, direction in enumerate(PassDirection, 1):
            deal = Deal(players(), self.rules, 7, number)
            deal.deal_cards()
            before = tuple(player.hand.snapshot() for player in deal.state.players)
            self.assertEqual(deal.state.pass_direction, direction)
            if direction == PassDirection.HOLD:
                self.assertEqual(deal.state.phase, DealPhase.READY)
                self.assertEqual(deal.state.passing, ())
                continue
            selections = tuple(hand[:3] for hand in before)
            with self.assertRaises(ValueError):
                Pass.execute(deal.state, self.rules, selections[:3] + ((before[3][0],) * 3,))
            self.assertEqual(before, tuple(player.hand.snapshot() for player in deal.state.players))
            self.assertEqual(deal.state.phase, DealPhase.PASSING)
            records = Pass.execute(deal.state, self.rules, selections)
            self.assertEqual(deal.state.phase, DealPhase.READY)
            for record in records:
                self.assertEqual(record.receiver, direction.receiver(record.sender))
                self.assertTrue(set(record.cards).issubset(deal.state.players[record.receiver].hand))
            self.assertTrue(all(len(player.hand) == 13 for player in deal.state.players))
            self.assertEqual(len({card for p in deal.state.players for card in p.hand}), 52)

    def test_play_validated_before_mutation(self):
        deal = Deal(players(), self.rules, 12, 4)
        deal.deal_cards()
        deal.start_play()
        seat = deal.state.current_seat
        observation = deal.get_observation(seat)
        self.assertEqual(observation.legal_cards, (TWO_OF_CLUBS,))
        before = deal.state.trick_records(), tuple(p.hand.snapshot() for p in deal.state.players)
        invalid_card = next(card for card in observation.hand if card != TWO_OF_CLUBS)
        for wrong_seat, card in ((seat, invalid_card), ((seat + 1) % 4, TWO_OF_CLUBS)):
            with self.assertRaises(ValueError):
                Play.execute(deal.state, self.rules, wrong_seat, card)
            self.assertEqual(before, (deal.state.trick_records(), tuple(p.hand.snapshot() for p in deal.state.players)))
        Play.execute(deal.state, self.rules, seat, TWO_OF_CLUBS)
        self.assertNotIn(TWO_OF_CLUBS, deal.state.players[seat].hand)
        self.assertEqual(deal.state.current_seat, (seat + 1) % 4)

    def test_complete_game_and_seed_reproducibility(self):
        def make(seed):
            return Game(tuple(create_strategy(seed + seat) for seat in range(4)), self.rules, 123)

        first = make(0)
        result = first.run()
        second = make(0)
        self.assertEqual(second.run(), result)
        self.assertEqual(first.history, second.history)
        third = make(100)
        third.run()
        self.assertEqual(tuple(record.seed for record in first.history.deals)[:2],
                         tuple(record.seed for record in third.history.deals)[:2])
        rng = Random(123)
        accumulated = [0] * 4
        for record in first.history.deals:
            self.assertEqual(record.seed, rng.getrandbits(64))
            self.assert_legal_history(record)
            for seat, delta in enumerate(record.public.result.score_deltas):
                accumulated[seat] += delta
        self.assertEqual(tuple(accumulated), result.final_scores)
        self.assertGreaterEqual(max(result.final_scores), self.rules.game.score_limit)
        self.assertEqual(result.rankings, rank_scores(result.final_scores))
        self.assertEqual(result.winners, tuple(seat for seat, rank in enumerate(result.rankings) if rank == 1))
        self.assertEqual(first.run(), result)
        with self.assertRaises(ValueError):
            first.play_deal()

        with TemporaryDirectory() as directory:
            path = Path(directory) / "game.json"
            first.history.export_json(path)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["seed"], 123)
            self.assertEqual(saved["deals"][0]["seed"], first.history.deals[0].seed)
            self.assertEqual(saved["ruleset"]["name"], "standard")

    def assert_legal_history(self, history):
        deck = Deck.standard()
        deck.shuffle(Random(history.seed))
        hands = [[] for _ in range(4)]
        while len(deck):
            for hand in hands:
                hand.append(deck.draw())
        for record in history.passing:
            for card in record.cards:
                hands[record.sender].remove(card)
        for record in history.passing:
            hands[record.receiver].extend(record.cards)
        self.assertEqual(len(history.public.tricks), 13)
        self.assertEqual(history.public.tricks[0].plays[0].card, TWO_OF_CLUBS)
        completed = []
        for trick in history.public.tricks:
            if completed:
                self.assertEqual(trick.leader, completed[-1].winner)
            for index, play in enumerate(trick.plays):
                context = self.rules.play_context((*completed, TrickRecord(trick.leader, trick.plays[:index])))
                self.assertIn(play.card, self.rules.get_legal_cards(hands[play.seat], context))
                hands[play.seat].remove(play.card)
            self.assertEqual(self.rules.get_trick_winner(trick), trick.winner)
            completed.append(trick)
        self.assertTrue(all(not hand for hand in hands))
        result = history.public.result
        self.assertEqual(self.rules.calculate_scores(completed, result.settlement_choice), result)
        if result.moon_shooter is None:
            self.assertEqual(sum(result.score_deltas), 26)

    def test_observation_privacy_and_immutable_history(self):
        strategies = tuple(RecordingStrategy(seat) for seat in range(4))
        game = Game(strategies, self.rules, 42)
        game.play_deal()
        opening = next(obs for strategy in strategies for obs in strategy.observations
                       if obs.public.phase == DealPhase.PLAYING and not obs.public.tricks[0].plays)
        first_history = game.history.deals[0]
        snapshot = asdict(opening)
        game.play_deal()
        self.assertEqual(asdict(opening), snapshot)
        self.assertEqual(opening.public.tricks[0].plays, ())
        self.assertEqual(len(opening.hand), 13)
        with self.assertRaises(FrozenInstanceError):
            opening.seat = 0
        for seat, strategy in enumerate(strategies):
            for obs in strategy.observations:
                self.assertEqual(obs.seat, seat)
                self.assertTrue(all(seat in (record.sender, record.receiver) for record in obs.pass_history))
                self.assertFalse(hasattr(obs.public, "seed"))
                self.assertFalse(hasattr(obs.public, "players"))
                self.assertFalse(hasattr(obs.public, "passing"))
                self.assertTrue(set(obs.legal_cards).issubset(obs.hand))
                if obs.public.phase == DealPhase.PLAYING:
                    self.assertEqual(obs.legal_cards, self.rules.get_legal_cards(
                        obs.hand, self.rules.play_context(obs.public.tricks)))
                if obs.public.deal_number == 2:
                    self.assertIs(obs.public.deal_history[0], first_history.public)
                    self.assertEqual(obs.public.scores, first_history.public.result.score_deltas)

    def test_strategy_settlement_only_when_applicable(self):
        for mode in ShootMoonMode:
            rules = replace(self.rules, scoring=replace(self.rules.scoring, shoot_moon_mode=mode))
            strategies = tuple(RecordingStrategy(seat) for seat in range(4))
            deal = Deal(tuple(Player(PlayerState(seat), strategy) for seat, strategy in enumerate(strategies)),
                        rules, 0)
            for record in moon_tricks():
                trick = Trick(record.leader, list(record.plays))
                trick.finish(record.winner)
                deal.state.tricks.append(trick)
            deal.state.phase = DealPhase.SETTLING
            result = deal.settle()
            self.assertEqual(result.moon_shooter, 0)
            self.assertEqual(strategies[0].settlements, int(mode == ShootMoonMode.PLAYER_CHOICE))
            self.assertTrue(all(strategy.settlements == 0 for strategy in strategies[1:]))

    def test_shared_first_place_in_real_game(self):
        rules = replace(self.rules, game=GameRules(1))
        game = Game(tuple(create_strategy(seat) for seat in range(4)), rules, 12)
        result = game.run()
        self.assertEqual(result.winners, (0, 1))
        self.assertEqual(result.rankings, (1, 1, 4, 3))

    def test_game_can_retry_after_invalid_action_without_consuming_deal_seed(self):
        failed = False

        class RetryStrategy(RandomStrategy):
            def choose_play(self, observation):
                nonlocal failed
                if not failed:
                    failed = True
                    return None
                return super().choose_play(observation)

        game = Game(tuple(RetryStrategy(seat) for seat in range(4)), self.rules, 91)
        with self.assertRaises(ValueError):
            game.play_deal()
        self.assertEqual(game.state.scores, (0, 0, 0, 0))
        self.assertEqual(game.state.deal_results, ())
        self.assertEqual(game.state.current_deal.trick_records()[0].plays, ())
        reference = Game(tuple(create_strategy(seat) for seat in range(4)), self.rules, 91)
        self.assertEqual(game.play_deal(), reference.play_deal())
        self.assertEqual(game.history, reference.history)
