"""Moon based on Rubis V1.6."""

from dataclasses import replace
from itertools import combinations
from random import Random

import numpy as np

from hearts.core.card import Card, Suit
from hearts.core.observation import PrivateObservation
from hearts.core.rules import RuleSet
from ..rubis_v1.memory import CARDS, CARD_INDEX, DealMemory
from ..rubis_v1.passing import PassingScore, _Scenarios
from ..rubis_v1.playing import PlayScore
from ..rubis_v1_5.passing import FastPassing
from ..rubis_v1_5.playing import PlayingV15
from ..rubis_v1_6.API import RubisV16, _point_state


def _moon_options(original: tuple[int, ...]) -> list[tuple[int, ...]]:
    low = tuple(i for i in original if CARDS[i].rank <= 11)
    if len(low) >= 3:
        return list(combinations(low, 3))
    # At most ten cards are aces, kings or the queens of hearts and spades.
    queens = [i for i in original
              if CARDS[i].rank == 12 and CARDS[i].suit in (Suit.CLUBS, Suit.DIAMONDS)]
    return [tuple(sorted(low + extra)) for extra in combinations(queens, 3 - len(low))]


class LockedMoonPassing(FastPassing):
    def evaluate(self, observation: PrivateObservation, seed: int) -> tuple[PassingScore, ...]:
        scores = super().evaluate(observation, seed)
        original = tuple(sorted(CARD_INDEX[c] for c in observation.hand))
        allowed = {tuple(CARDS[i] for i in option) for option in _moon_options(original)}
        candidates = (s for s in scores if s.cards in allowed)
        return tuple(sorted(candidates, key=lambda s: s.loss, reverse=True))

    def choose_pass(self, observation: PrivateObservation, seed: int) -> tuple[Card, ...]:
        if observation.public.ruleset != RuleSet.standard():
            return self.evaluate(observation, seed)[0].cards
        original = tuple(sorted(CARD_INDEX[c] for c in observation.hand))
        scenarios = _Scenarios(original, self.incoming_samples, self.allocations_per_incoming, seed)
        options = _moon_options(original)
        best = int(np.argmax(self.losses(original, options, scenarios)))
        return tuple(CARDS[i] for i in options[best])


class MoonPlaying(PlayingV15):
    def __init__(self, base: PlayingV15) -> None:
        super().__init__(base.risk, base.samples, base.rollouts)
        self.base = base

    def evaluate(
        self, observation: PrivateObservation, memory: DealMemory, rng: Random
    ) -> tuple[PlayScore, ...]:
        takers, _, _ = _point_state(observation)
        if takers - {observation.seat}:
            return self.base.evaluate(observation, memory, rng)
        scores = super().evaluate(observation, memory, rng)
        return tuple(sorted(scores, key=lambda s: s.loss, reverse=True))


class MoonStrategy(RubisV16):
    def __init__(self, seed: int | None = None, **kwargs) -> None:
        super().__init__(seed=seed, **kwargs)
        p = self.passing
        # FastPassing subtracts the void term. Moon rewards it when maximizing.
        weights = replace(p.weights, void=-0.25, anti_moon=0.0)
        self.passing = LockedMoonPassing(
            p.risk, weights, p.incoming_samples, p.allocations_per_incoming
        )
        self.playing = MoonPlaying(self.playing)


def create_strategy(seed: int | None = None, **parameters) -> MoonStrategy:
    return MoonStrategy(seed=seed, **parameters)
