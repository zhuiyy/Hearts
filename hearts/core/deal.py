from collections.abc import Sequence
from random import Random

from .card import TWO_OF_CLUBS
from .deck import Deck
from .hand import Hand
from .history import DealHistory, PublicDealHistory
from .observation import DealObserver, DealPhase, PrivateObservation, PublicState
from .passing import Pass
from .play import Play
from .player import Player
from .results import DealResult
from .rules import PassDirection, RuleSet, ShootMoonMode
from .state import DealState
from .trick import Trick


class Deal:
    def __init__(
        self, players: Sequence[Player], ruleset: RuleSet, seed: int,
        deal_number: int = 1, history: Sequence[DealHistory] = (),
    ) -> None:
        if tuple(player.state.seat for player in players) != (0, 1, 2, 3):
            raise ValueError("four players in seat order are required")
        if len({id(player.strategy) for player in players}) != 4:
            raise ValueError("each seat must have its own strategy instance")
        if type(seed) is not int or type(deal_number) is not int or deal_number < 1:
            raise ValueError("seed must be an integer and deal_number must be a positive integer")
        self.players = tuple(players)
        self.ruleset = ruleset
        self._public_history = tuple(record.public for record in history)
        self._past_passes = tuple(passing for record in history for passing in record.passing)
        self.state = DealState(
            deal_number, seed, tuple(player.state for player in self.players),
            ruleset.passing.direction_for(deal_number),
        )

    def deal_cards(self) -> None:
        if self.state.phase != DealPhase.DEALING:
            raise ValueError("deal has already distributed cards")
        deck = Deck.standard()
        deck.shuffle(Random(self.state.seed))
        for player in self.state.players:
            player.hand = Hand()
        while len(deck):
            for player in self.state.players:
                player.hand.add(deck.draw())
        self.state.phase = (
            DealPhase.READY if self.state.pass_direction == PassDirection.HOLD else DealPhase.PASSING
        )

    def get_public_state(self) -> PublicState:
        return PublicState(
            ruleset=self.ruleset,
            scores=self.state.scores,
            deal_number=self.state.deal_number,
            phase=self.state.phase,
            current_seat=self.state.current_seat,
            pass_direction=self.state.pass_direction,
            deal_history=self._public_history,
            tricks=self.state.trick_records(),
            deal_result=self.state.result,
        )

    def get_observation(self, seat: int) -> PrivateObservation:
        if type(seat) is not int or not 0 <= seat < 4:
            raise ValueError("invalid observation seat")
        return self.players[seat].get_observation(
            self.get_public_state(), self._past_passes + self.state.passing,
        )

    def pass_cards(self) -> None:
        if self.state.phase != DealPhase.PASSING:
            raise ValueError("deal is not awaiting passing")
        selections = tuple(player.choose_pass(self.get_observation(seat)) for seat, player in enumerate(self.players))
        Pass.execute(self.state, self.ruleset, selections)

    def start_play(self) -> None:
        if self.state.phase != DealPhase.READY:
            raise ValueError("deal is not ready for play")
        leader = next(player.seat for player in self.state.players if TWO_OF_CLUBS in player.hand)
        self.state.tricks.append(Trick(leader))
        self.state.phase = DealPhase.PLAYING

    def play_next(self) -> None:
        seat = self.state.current_seat
        if self.state.phase != DealPhase.PLAYING or seat is None:
            raise ValueError("deal is not awaiting a play")
        card = self.players[seat].choose_play(self.get_observation(seat))
        Play.execute(self.state, self.ruleset, seat, card)

    def settle(self) -> DealResult:
        if self.state.phase != DealPhase.SETTLING:
            raise ValueError("deal is not awaiting settlement")
        tricks = self.state.trick_records()
        choice = None
        if self.ruleset.scoring.shoot_moon_mode == ShootMoonMode.PLAYER_CHOICE:
            shooter = self.ruleset.get_moon_shooter(tricks)
            if shooter is not None:
                choice = self.players[shooter].choose_settlement(self.get_observation(shooter))
        result = self.ruleset.calculate_scores(tricks, choice)
        self.state.result = result
        self.state.phase = DealPhase.FINISHED
        return result

    def _notify(self, observer: DealObserver | None) -> None:
        if observer is None:
            return
        public = self.get_public_state()
        pass_history = self._past_passes + self.state.passing
        observations = tuple(
            self.players[seat].get_observation(public, pass_history) for seat in observer.seats
        )
        observer.on_state(public, observations)

    def run(self, observer: DealObserver | None = None) -> DealResult:
        if observer is not None and any(type(seat) is not int or not 0 <= seat < 4 for seat in observer.seats):
            raise ValueError("invalid observer seat")
        if self.state.phase == DealPhase.DEALING:
            self.deal_cards()
            self._notify(observer)
        if self.state.phase == DealPhase.PASSING:
            self.pass_cards()
            self._notify(observer)
        if self.state.phase == DealPhase.READY:
            self.start_play()
            self._notify(observer)
        while self.state.phase == DealPhase.PLAYING:
            self.play_next()
            self._notify(observer)
        if self.state.phase == DealPhase.SETTLING:
            self.settle()
            self._notify(observer)
        if self.state.result is None:
            raise RuntimeError("deal finished without a result")
        return self.state.result

    @property
    def history(self) -> DealHistory:
        if self.state.phase != DealPhase.FINISHED or self.state.result is None:
            raise ValueError("history requires a completed deal")
        public = PublicDealHistory(
            self.state.deal_number, self.state.pass_direction,
            self.state.trick_records(), self.state.result,
        )
        return DealHistory(public, self.state.seed, self.state.passing)
