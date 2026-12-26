"""Sample a joint (passing, playing) policy once per deal, before using the hand."""

from math import isfinite
from random import Random

from .. import STRATEGY_LABELS, strategy_factory


class PhaseStrategy:
    """Fresh private agents per deal. Playing learns actual transfers from the observation."""

    def __init__(self, passing, playing, seed=None, parameters=None):
        for name in (passing, playing):
            if name not in STRATEGY_LABELS:
                raise ValueError(f"unknown phase strategy: {name}")
        self.pair = passing, playing
        self.parameters = parameters or {}
        self.rng = Random(seed)
        self.deal_number = None

    def _start(self, obs):
        number = obs.public.deal_number
        if self.deal_number == number:
            return
        self.deal_number = number
        self.passer, self.player = (
            strategy_factory(name)(seed=self.rng.getrandbits(64), **self.parameters.get(name, {}))
            for name in self.pair
        )

    def choose_pass(self, observation):
        self._start(observation)
        return self.passer.choose_pass(observation)

    def choose_play(self, observation):
        self._start(observation)
        return self.player.choose_play(observation)

    def choose_settlement(self, observation):
        self._start(observation)
        return self.player.choose_settlement(observation)


class RubisV2:
    """No implicit weights. The caller must supply the distribution being tested."""

    def __init__(self, weights, seed=None, parameters=None):
        self.pairs = tuple(weights)
        self.weights = tuple(weights.values())
        if (not self.pairs or any(not isfinite(v) or v < 0 for v in self.weights)
                or not 0 < sum(self.weights) < float("inf")):
            raise ValueError("need finite, nonnegative weights with a positive total")
        for pair in self.pairs:
            if not isinstance(pair, tuple) or len(pair) != 2 or any(s not in STRATEGY_LABELS for s in pair):
                raise ValueError("weights must be keyed by (passing, playing) strategy IDs")
        self.parameters = parameters
        self.rng = Random(seed)
        self.active = None

    def _policy(self, obs):
        if self.active is None or self.active.deal_number != obs.public.deal_number:
            pair = self.rng.choices(self.pairs, weights=self.weights, k=1)[0]
            self.active = PhaseStrategy(*pair, seed=self.rng.getrandbits(64), parameters=self.parameters)
        return self.active

    def choose_pass(self, observation):
        return self._policy(observation).choose_pass(observation)

    def choose_play(self, observation):
        return self._policy(observation).choose_play(observation)

    def choose_settlement(self, observation):
        return self._policy(observation).choose_settlement(observation)


def create_strategy(seed=None, *, weights, parameters=None):
    return RubisV2(weights, seed=seed, parameters=parameters)
