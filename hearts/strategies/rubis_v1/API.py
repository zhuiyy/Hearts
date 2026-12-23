"""Complete ordinary-avoidance Rubis V1 strategy."""

from functools import lru_cache
from pathlib import Path
from random import Random

from hearts.core.card import Card
from hearts.core.observation import PrivateObservation
from hearts.core.results import SettlementChoice

from .memory import DealMemory
from .passing import PassingV1
from .passing_risk import PassingRiskTable
from .playing import PlayingV1, PlayScore
from .playing_risk import DEFAULT_DIRECTORY, TABLE_NAME, PlayingRiskTable


@lru_cache(maxsize=4)
def _load_tables(directory: Path) -> tuple[PassingRiskTable, PlayingRiskTable]:
    return PassingRiskTable(directory / "passing_hand_risk.npz"), PlayingRiskTable(directory / TABLE_NAME)


class RubisV1:
    def __init__(self, seed: int | None = None, risk_directory: str | Path = DEFAULT_DIRECTORY,
                 samples: int = 256, incoming_samples: int = 128, allocations_per_incoming: int = 64) -> None:
        self._rng = Random(seed)
        passing_risk, playing_risk = _load_tables(Path(risk_directory).resolve())
        self.passing = PassingV1(passing_risk, incoming_samples=incoming_samples,
                                 allocations_per_incoming=allocations_per_incoming)
        self.playing = PlayingV1(playing_risk, samples)
        self.memory = DealMemory()
        self.last_scores: tuple[PlayScore, ...] = ()

    def reset(self) -> None:
        self.memory.reset()
        self.last_scores = ()

    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]:
        self.reset()
        self.memory.update(observation)
        return self.passing.choose_pass(observation, self._rng.getrandbits(64))

    def choose_play(self, observation: PrivateObservation) -> Card:
        self.memory.update(observation)
        if len(observation.legal_cards) == 1:
            self.last_scores = ()
            return observation.legal_cards[0]
        self.last_scores = self.playing.evaluate(observation, self.memory, self._rng)
        return self.last_scores[0].card

    def choose_settlement(self, observation: PrivateObservation) -> SettlementChoice:
        return SettlementChoice.SUBTRACT_SELF


def create_strategy(seed: int | None = None, **parameters) -> RubisV1:
    return RubisV1(seed, **parameters)
