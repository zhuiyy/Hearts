"""A human decision provider, independent of any particular user interface."""

from collections.abc import Callable

from hearts.core.card import Card
from hearts.core.observation import PrivateObservation
from hearts.core.results import SettlementChoice


class HumanStrategy:
    def __init__(self, request: Callable, seed: int | None = None) -> None:
        self.request = request

    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]:
        return tuple(self.request("pass", observation))

    def choose_play(self, observation: PrivateObservation) -> Card:
        return self.request("play", observation)

    def choose_settlement(self, observation: PrivateObservation) -> SettlementChoice:
        return self.request("settle", observation)


def create_strategy(seed: int | None = None, *, request: Callable) -> HumanStrategy:
    return HumanStrategy(request=request, seed=seed)
