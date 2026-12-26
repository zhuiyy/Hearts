"""V1.6-based challengers. Do not change the frozen V1/V1.5/V1.6 policies."""

from dataclasses import dataclass, replace
from math import isfinite
from random import Random

from ..moon.passing import MoonPassing
from ..rubis_v1.memory import CARD_INDEX
from ..rubis_v1_5.playing import PlayingV15
from ..rubis_v1_6.API import DefenceScore, OwnHeartPlaying, RubisV16


@dataclass(frozen=True, slots=True)
class StrongDefenceScore(DefenceScore):
    bonus: float

    @property
    def loss(self):
        return self.current_risk + self.remaining_risk - self.bonus * self.any_heart_probability


class StrongDefence(OwnHeartPlaying):
    def __init__(self, risk, samples, rollouts, bonus):
        super().__init__(risk, samples, rollouts)
        self.bonus = bonus

    def evaluate(self, observation, memory, rng):
        scores = super().evaluate(observation, memory, rng)
        if not isinstance(scores[0], DefenceScore):
            return scores
        stronger = (StrongDefenceScore(s.card, s.trick_risks, s.seat, s.remaining_hearts,
                                       s.remaining_pig, s.any_heart_probability, self.bonus,
                                       break_probability=s.break_probability)
                    for s in scores)
        return tuple(sorted(stronger, key=lambda s: (s.loss, CARD_INDEX[s.card])))


class AntiMoonV16(RubisV16):
    def __init__(self, seed=None, bonus=6, **kwargs):
        if not isfinite(bonus) or bonus < 0:
            raise ValueError("bonus must be finite and nonnegative")
        super().__init__(seed=seed, **kwargs)
        p = self.playing
        self.playing = StrongDefence(p.risk, p.samples, p.rollouts, bonus)


class MadV16(RubisV16):
    def __init__(self, seed=None, theta=2/13, **kwargs):
        if not 0 <= theta <= 1:
            raise ValueError("theta must lie in [0, 1]")
        super().__init__(seed=seed, own_only=True, **kwargs)
        self.theta = theta
        self.noise = Random(None if seed is None else f"mad16:{seed}")

    def choose_pass(self, observation):
        if self.noise.random() < self.theta:
            self.reset()
            self.memory.update(observation)
            return tuple(self.noise.sample(observation.hand, observation.public.ruleset.passing.pass_count))
        return super().choose_pass(observation)

    def choose_play(self, observation):
        if self.noise.random() < self.theta:
            self.memory.update(observation)
            self.last_scores = ()
            return self.noise.choice(observation.legal_cards)
        return super().choose_play(observation)


class MoonPlaying(PlayingV15):
    def evaluate(self, observation, memory, rng):
        # The undefended V1.6 score is exactly V1.5. Keep trying even after a split.
        scores = super().evaluate(observation, memory, rng)
        return tuple(sorted(scores, key=lambda s: s.loss, reverse=True))


class MoonV16(RubisV16):
    def __init__(self, seed=None, **kwargs):
        super().__init__(seed=seed, **kwargs)
        p = self.passing
        self.passing = MoonPassing(p.risk, p.incoming_samples, p.allocations_per_incoming)
        q = self.playing
        self.playing = MoonPlaying(q.risk, q.samples, q.rollouts)


class GreedyPlaying(OwnHeartPlaying):
    def evaluate(self, observation, memory, rng):
        # Remove only the residual hand value, preserving V1.6 defence.
        scores = super().evaluate(observation, memory, rng)
        ranked = sorted((replace(s, remaining_hearts=0., remaining_pig=0.) for s in scores),
                        key=lambda s: (s.loss, CARD_INDEX[s.card]))
        tied = [s for s in ranked if s.loss == ranked[0].loss]
        if len(tied) > 1:
            chosen = rng.choice(tied)
            ranked.remove(chosen)
            ranked.insert(0, chosen)
        return tuple(ranked)


class GreedyV16(RubisV16):
    def __init__(self, seed=None, **kwargs):
        super().__init__(seed=seed, **kwargs)
        p = self.playing
        self.playing = GreedyPlaying(p.risk, p.samples, p.rollouts)


VARIANTS = {
    "mad_rubis_v1_6": MadV16,
    "anti_moon_rubis_v1_6": AntiMoonV16,
    "moon_v1_6": MoonV16,
    "greedy_rubis_v1_6": GreedyV16,
}
