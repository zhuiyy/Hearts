from dataclasses import dataclass, field
from typing import Protocol

from .card import Card
from .hand import Hand
from .history import PassRecord
from .observation import DealPhase, PrivateObservation, PublicState
from .results import SettlementChoice


class Strategy(Protocol):
    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]: ...

    def choose_play(self, observation: PrivateObservation) -> Card: ...

    def choose_settlement(self, observation: PrivateObservation) -> SettlementChoice: ...


@dataclass(slots=True)
class PlayerState:
    seat: int
    score: int = 0
    hand: Hand = field(default_factory=Hand)

    def __post_init__(self) -> None:
        if type(self.seat) is not int or not 0 <= self.seat < 4:
            raise ValueError("seat must be an integer from 0 to 3")


@dataclass(slots=True)
class Player:
    state: PlayerState
    strategy: Strategy

    def get_legal_cards(self, public_state: PublicState) -> tuple[Card, ...]:
        if public_state.phase != DealPhase.PLAYING or public_state.current_seat != self.state.seat:
            return ()
        rules = public_state.ruleset
        return rules.get_legal_cards(self.state.hand, rules.play_context(public_state.tricks))

    def get_observation(
        self, public_state: PublicState, pass_history: tuple[PassRecord, ...] = (),
    ) -> PrivateObservation:
        seat = self.state.seat
        visible_passes = tuple(
            record for record in pass_history if seat in (record.sender, record.receiver)
        )
        return PrivateObservation(
            public_state, seat, self.state.hand.snapshot(), visible_passes,
            self.get_legal_cards(public_state),
        )

    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]:
        return self.strategy.choose_pass(observation)

    def choose_play(self, observation: PrivateObservation) -> Card:
        return self.strategy.choose_play(observation)

    def choose_settlement(self, observation: PrivateObservation) -> SettlementChoice:
        return self.strategy.choose_settlement(observation)
