"""Play for penalty cards throughout a deal, even after a failed moon."""

from random import Random

from hearts.core.observation import PrivateObservation
from hearts.strategies.rubis_v1.API import RubisV1
from hearts.strategies.rubis_v1.memory import DealMemory
from hearts.strategies.rubis_v1.playing import PlayingV1, PlayScore

from .passing import MoonPassing


class MoonPlaying(PlayingV1):
    def evaluate(self, observation: PrivateObservation, memory: DealMemory, rng: Random) -> tuple[PlayScore, ...]:
        scores = super().evaluate(observation, memory, rng)
        # Stable sort preserves V1's ordering between exactly tied cards.
        return tuple(sorted(scores, key=lambda score: score.loss, reverse=True))


class MoonStrategy(RubisV1):
    def __init__(self, seed: int | None = None, **parameters) -> None:
        super().__init__(seed, **parameters)
        self.passing = MoonPassing(self.passing.risk, self.passing.incoming_samples,
                                   self.passing.allocations_per_incoming)
        self.playing = MoonPlaying(self.playing.risk, self.playing.samples)


def create_strategy(seed: int | None = None, **parameters) -> MoonStrategy:
    return MoonStrategy(seed, **parameters)
