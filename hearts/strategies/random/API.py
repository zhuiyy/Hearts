from random import Random

from hearts.core.card import Card
from hearts.core.observation import PrivateObservation
from hearts.core.results import SettlementChoice


class RandomStrategy:
    def __init__(self, seed: int | None = None) -> None:
        self._rng = Random(seed)

    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]:
        count = observation.public.ruleset.passing.pass_count
        return tuple(self._rng.sample(observation.hand, count))

    def choose_play(self, observation: PrivateObservation) -> Card:
        return self._rng.choice(observation.legal_cards)

    def choose_settlement(self, observation: PrivateObservation) -> SettlementChoice:
        return self._rng.choice(tuple(SettlementChoice))


def create_strategy(seed: int | None = None) -> RandomStrategy:
    return RandomStrategy(seed)
