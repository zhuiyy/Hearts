"""Rubis V1 passing and myopic, current-trick-only playing."""

from random import Random

from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import RuleSet
from hearts.strategies.rubis_v1.API import RubisV1
from hearts.strategies.rubis_v1.memory import CARD_INDEX, DealMemory
from hearts.strategies.rubis_v1.playing import PlayingV1, PlayScore, current_trick_risks
from hearts.strategies.rubis_v1.sampling import sample_allocations


class GreedyPlaying(PlayingV1):
    def evaluate(self, observation: PrivateObservation, memory: DealMemory, rng: Random) -> tuple[PlayScore, ...]:
        public = observation.public
        standard = RuleSet()
        if public.phase != DealPhase.PLAYING or public.current_seat != observation.seat:
            raise ValueError("Greedy Rubis V1 requires the current player's playing observation")
        if public.ruleset.play != standard.play or public.ruleset.scoring != standard.scoring:
            raise ValueError("Greedy Rubis V1 is calibrated for standard Hearts play and scoring rules")
        memory.update(observation)
        owners = sample_allocations(memory, observation.seat, self.samples, rng)
        scores = (
            PlayScore(card, current_trick_risks(observation, card, owners), observation.seat, 0.0, 0.0)
            for card in observation.legal_cards
        )
        ranked = sorted(scores, key=lambda s: (s.current_risk, CARD_INDEX[s.card]))
        tied = [s for s in ranked if s.current_risk == ranked[0].current_risk]
        if len(tied) > 1:
            # Keep last_scores[0] consistent with the action used in a replay.
            chosen = rng.choice(tied)
            ranked.remove(chosen)
            ranked.insert(0, chosen)
        return tuple(ranked)


class GreedyRubisV1(RubisV1):
    def __init__(self, seed: int | None = None, **parameters) -> None:
        super().__init__(seed, **parameters)
        self.playing = GreedyPlaying(self.playing.risk, self.playing.samples)


def create_strategy(seed: int | None = None, **parameters) -> GreedyRubisV1:
    return GreedyRubisV1(seed, **parameters)
