from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from .card import Card
from .history import PassRecord, PublicDealHistory
from .results import DealResult, Scores
from .rules import PassDirection, RuleSet
from .trick import TrickRecord


class DealPhase(str, Enum):
    DEALING = "dealing"
    PASSING = "passing"
    READY = "ready"
    PLAYING = "playing"
    SETTLING = "settling"
    FINISHED = "finished"


@dataclass(frozen=True, slots=True)
class PublicState:
    ruleset: RuleSet
    scores: Scores
    deal_number: int
    phase: DealPhase
    current_seat: int | None
    pass_direction: PassDirection
    deal_history: tuple[PublicDealHistory, ...]
    tricks: tuple[TrickRecord, ...]
    deal_result: DealResult | None = None


@dataclass(frozen=True, slots=True)
class PrivateObservation:
    public: PublicState
    seat: int
    hand: tuple[Card, ...]
    pass_history: tuple[PassRecord, ...]
    legal_cards: tuple[Card, ...]


class DealObserver(Protocol):
    @property
    def seats(self) -> tuple[int, ...]: ...

    def on_state(self, public: PublicState, observations: tuple[PrivateObservation, ...]) -> None: ...
