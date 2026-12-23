from dataclasses import dataclass
from enum import Enum


Scores = tuple[int, int, int, int]


class SettlementChoice(str, Enum):
    SUBTRACT_SELF = "subtract_self"
    ADD_TO_OTHERS = "add_to_others"


@dataclass(frozen=True, slots=True)
class DealResult:
    score_deltas: Scores
    moon_shooter: int | None = None
    settlement_choice: SettlementChoice | None = None


@dataclass(frozen=True, slots=True)
class GameResult:
    final_scores: Scores
    rankings: Scores
    winners: tuple[int, ...]
    deal_count: int


def rank_scores(scores: Scores) -> Scores:
    return tuple(1 + sum(other < score for other in scores) for score in scores)
