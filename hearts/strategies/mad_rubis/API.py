"""Mad Rubis based on Rubis V1.6."""

from random import Random

from hearts.core.card import Card
from hearts.core.observation import PrivateObservation
from ..rubis_v1_6.API import RubisV16


class MadRubis(RubisV16):
    def __init__(self, seed: int | None = None, theta: float = 2 / 13, **kwargs) -> None:
        if not 0 <= theta <= 1:
            raise ValueError("theta must lie in [0, 1]")
        super().__init__(seed=seed, **kwargs)
        self.theta = theta
        self.noise = Random(None if seed is None else f"mad16:{seed}")

    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]:
        if self.noise.random() < self.theta:
            self.reset()
            self.memory.update(observation)
            count = observation.public.ruleset.passing.pass_count
            return tuple(self.noise.sample(observation.hand, count))
        return super().choose_pass(observation)

    def choose_play(self, observation: PrivateObservation) -> Card:
        if self.noise.random() < self.theta:
            self.memory.update(observation)
            self.last_scores = ()
            return self.noise.choice(observation.legal_cards)
        return super().choose_play(observation)


def create_strategy(seed: int | None = None, **parameters) -> MadRubis:
    return MadRubis(seed=seed, **parameters)
