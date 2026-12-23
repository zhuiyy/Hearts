from dataclasses import dataclass, field

from .history import DealHistory, PassRecord
from .observation import DealPhase
from .player import PlayerState
from .results import DealResult, GameResult, Scores
from .rules import PassDirection, RuleSet
from .trick import Trick, TrickRecord


@dataclass(slots=True)
class DealState:
    deal_number: int
    seed: int
    players: tuple[PlayerState, ...]
    pass_direction: PassDirection
    phase: DealPhase = DealPhase.DEALING
    passing: tuple[PassRecord, ...] = ()
    tricks: list[Trick] = field(default_factory=list)
    result: DealResult | None = None

    @property
    def current_seat(self) -> int | None:
        if self.phase == DealPhase.PLAYING and self.tricks:
            return self.tricks[-1].next_seat
        return None

    def trick_records(self) -> tuple[TrickRecord, ...]:
        return tuple(trick.snapshot() for trick in self.tricks)

    @property
    def scores(self) -> Scores:
        return tuple(player.score for player in self.players)


@dataclass(slots=True)
class GameState:
    ruleset: RuleSet
    seed: int
    players: tuple[PlayerState, ...]
    current_deal: DealState | None = None
    deal_history: list[DealHistory] = field(default_factory=list)
    result: GameResult | None = None

    @property
    def scores(self) -> Scores:
        return tuple(player.score for player in self.players)

    @property
    def deal_results(self) -> tuple[DealResult, ...]:
        return tuple(history.public.result for history in self.deal_history)
