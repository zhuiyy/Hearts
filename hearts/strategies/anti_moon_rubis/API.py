"""Anti-Moon Rubis based on Rubis V1.6."""

from dataclasses import dataclass
from math import isfinite
from random import Random

import numpy as np

from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import RuleSet
from ..rubis_v1.memory import CARD_INDEX, DealMemory
from ..rubis_v1.playing import PlayScore, TrickRisk
from ..rubis_v1.sampling import sample_allocations
from ..rubis_v1_5.playing import PlayingV15, finish_trick, world
from ..rubis_v1_6.API import DefenceScore, RubisV16, _keep_high_heart, _point_state


@dataclass(frozen=True, slots=True)
class AntiMoonScore(DefenceScore):
    bonus: float

    @property
    def loss(self) -> float:
        return self.current_risk + self.remaining_risk - self.bonus * self.break_probability


def _point_risks(obs, card, worlds, collector):
    totals = np.zeros((4, 3))
    own = breaks = 0
    for scenario in worlds:
        winner, hearts, queen = finish_trick(obs, card, scenario)
        totals[winner] += (1, hearts, queen)
        own += winner == obs.seat and hearts > 0
        # A queen and hearts in the same trick still break the moon only once.
        breaks += winner != collector and (hearts > 0 or queen > 0)
    risks = tuple(TrickRisk(*map(float, row)) for row in totals / len(worlds))
    return risks, own / len(worlds), breaks / len(worlds)


class AntiMoonPlaying(PlayingV15):
    def __init__(self, risk, samples: int, rollouts: int, bonus: float) -> None:
        super().__init__(risk, samples, rollouts)
        self.bonus = bonus

    def evaluate(
        self, observation: PrivateObservation, memory: DealMemory, rng: Random
    ) -> tuple[PlayScore, ...]:
        takers, queen, hearts = _point_state(observation)
        if observation.seat in takers or len(takers) > 1 or (queen and hearts == 13):
            return super().evaluate(observation, memory, rng)
        if takers:
            scores = self._defend(observation, memory, rng, next(iter(takers)))
        else:
            scores = super().evaluate(observation, memory, rng)
        return _keep_high_heart(observation, scores, early_ak=False)

    def _defend(self, obs, memory, rng, collector):
        public = obs.public
        if public.phase != DealPhase.PLAYING or public.current_seat != obs.seat:
            raise ValueError("expected the acting player's observation")
        if public.ruleset.play != RuleSet().play or public.ruleset.scoring != RuleSet().scoring:
            raise ValueError("Anti-Moon requires standard play and scoring")
        memory.update(obs)
        owners = sample_allocations(memory, obs.seat, self.samples, rng)
        if len(public.tricks[-1].plays) == 3:
            worlds = [((), (), ())]
        else:
            worlds = [world(obs, row, rng) for row in owners[:self.rollouts]]
        scores = []
        for card in sorted(obs.legal_cards, key=CARD_INDEX.__getitem__):
            risks, own, split = _point_risks(obs, card, worlds, collector)
            remaining = owners.copy()
            remaining[:, CARD_INDEX[card]] = -1
            h, q = self.risk.estimate(remaining, obs.seat)
            scores.append(AntiMoonScore(
                card, risks, obs.seat, float(h.mean()), float(q.mean()), own, self.bonus,
                break_probability=split,
            ))
        return tuple(sorted(scores, key=lambda score: score.loss))


class AntiMoonRubis(RubisV16):
    def __init__(
        self, seed: int | None = None, bonus: float = 13, **kwargs
    ) -> None:
        if not isfinite(bonus) or bonus < 0:
            raise ValueError("bonus must be finite and nonnegative")
        super().__init__(seed=seed, **kwargs)
        p = self.playing
        self.playing = AntiMoonPlaying(p.risk, p.samples, p.rollouts, bonus)


def create_strategy(seed: int | None = None, **parameters) -> AntiMoonRubis:
    return AntiMoonRubis(seed=seed, **parameters)
