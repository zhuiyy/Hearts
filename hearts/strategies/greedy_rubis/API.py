"""Greedy Rubis based on Rubis V1.6."""

from random import Random

from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import RuleSet
from ..rubis_v1.memory import CARD_INDEX, DealMemory
from ..rubis_v1.playing import PlayScore
from ..rubis_v1.sampling import sample_allocations
from ..rubis_v1_5.playing import PlayingV15, trick_risks, world
from ..rubis_v1_6.API import DefenceScore, RubisV16, defended_risks, lone_collector


class GreedyPlaying(PlayingV15):
    def evaluate(
        self, observation: PrivateObservation, memory: DealMemory, rng: Random
    ) -> tuple[PlayScore, ...]:
        public = observation.public
        seat = observation.seat
        if public.phase != DealPhase.PLAYING or public.current_seat != seat:
            raise ValueError("expected the acting player's observation")
        if public.ruleset.play != RuleSet().play or public.ruleset.scoring != RuleSet().scoring:
            raise ValueError("Greedy Rubis requires standard play and scoring")
        memory.update(observation)
        collector = lone_collector(observation)
        # Keep V1.6's sampling stream even when the last seat settles exactly.
        owners = sample_allocations(memory, seat, self.samples, rng)
        if len(public.tricks[-1].plays) == 3:
            worlds = [((), (), ())]
        else:
            worlds = [world(observation, row, rng) for row in owners[:self.rollouts]]

        ranked = []
        for card in sorted(observation.legal_cards, key=CARD_INDEX.__getitem__):
            if collector is None:
                risks = trick_risks(observation, card, worlds)
                ranked.append(PlayScore(card, risks, seat, 0.0, 0.0))
            else:
                risks, own, split = defended_risks(observation, card, worlds, collector)
                ranked.append(DefenceScore(
                    card, risks, seat, 0.0, 0.0, own, break_probability=split
                ))
        ranked.sort(key=lambda s: s.loss)
        tied = [s for s in ranked if s.loss == ranked[0].loss]
        if len(tied) > 1:
            chosen = rng.choice(tied)
            ranked.remove(chosen)
            ranked.insert(0, chosen)
        return tuple(ranked)


class GreedyRubis(RubisV16):
    def __init__(self, seed: int | None = None, **kwargs) -> None:
        super().__init__(seed=seed, **kwargs)
        p = self.playing
        self.playing = GreedyPlaying(p.risk, p.samples, p.rollouts)


def create_strategy(seed: int | None = None, **parameters) -> GreedyRubis:
    return GreedyRubis(seed=seed, **parameters)
