import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .card import Card
from .results import DealResult, GameResult
from .rules import PassDirection, RuleSet
from .trick import TrickRecord


@dataclass(frozen=True, slots=True)
class PassRecord:
    deal_number: int
    sender: int
    receiver: int
    cards: tuple[Card, ...]


@dataclass(frozen=True, slots=True)
class PublicDealHistory:
    deal_number: int
    pass_direction: PassDirection
    tricks: tuple[TrickRecord, ...]
    result: DealResult


@dataclass(frozen=True, slots=True)
class DealHistory:
    public: PublicDealHistory
    seed: int
    passing: tuple[PassRecord, ...]


@dataclass(frozen=True, slots=True)
class GameHistory:
    ruleset: RuleSet
    seed: int
    deals: tuple[DealHistory, ...]
    result: GameResult | None

    def export_json(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(asdict(self), file, indent=2, ensure_ascii=False)
