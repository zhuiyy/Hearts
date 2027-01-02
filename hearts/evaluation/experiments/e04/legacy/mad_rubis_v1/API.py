"""Rubis V1 with independent per-action deviations."""

from random import Random

from hearts.core.card import Card
from hearts.core.observation import PrivateObservation
from hearts.strategies.rubis_v1.API import RubisV1


DEFAULT_THETA = 2 / 13


class MadRubisV1(RubisV1):
    def __init__(self, seed: int | None = None, theta: float = DEFAULT_THETA, **parameters) -> None:
        if not 0.0 <= theta <= 1.0:
            raise ValueError("theta must lie in [0, 1]")
        super().__init__(seed, **parameters)
        self.theta = theta
        self._deviation_rng = Random(None if seed is None else f"mad:{seed}")

    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]:
        if self._deviation_rng.random() < self.theta:
            self.reset()
            self.memory.update(observation)
            count = observation.public.ruleset.passing.pass_count
            return tuple(self._deviation_rng.sample(observation.hand, count))
        return super().choose_pass(observation)

    def choose_play(self, observation: PrivateObservation) -> Card:
        if self._deviation_rng.random() < self.theta:
            self.memory.update(observation)
            self.last_scores = ()
            return self._deviation_rng.choice(observation.legal_cards)
        return super().choose_play(observation)


def create_strategy(seed: int | None = None, **parameters) -> MadRubisV1:
    return MadRubisV1(seed, **parameters)
