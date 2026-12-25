"""Rubis V1.5 plus a conditional preference for taking at least one heart."""

from dataclasses import dataclass
from random import Random

import numpy as np

from hearts.core.card import QUEEN_OF_SPADES, Suit
from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import RuleSet
from ..rubis_v1.memory import CARD_INDEX, DealMemory
from ..rubis_v1.playing import PlayScore, TrickRisk
from ..rubis_v1.sampling import sample_allocations
from ..rubis_v1_5.API import RubisV15
from ..rubis_v1_5.playing import PlayingV15, finish_trick, world

DEFENCE_BONUS = 4


def lone_collector(obs: PrivateObservation) -> int | None:
    """Return the opposing sole collector only after the queen's trick is over."""
    collector = None
    queen = False
    hearts = 0
    for trick in obs.public.tricks:
        if trick.winner is None:
            continue
        for p in trick.plays:
            if p.card == QUEEN_OF_SPADES:
                queen = True
            elif p.card.suit == Suit.HEARTS:
                hearts += 1
            else:
                continue
            if trick.winner == obs.seat or (collector is not None and collector != trick.winner):
                return None
            collector = trick.winner
    return collector if queen and hearts < 13 else None


@dataclass(frozen=True, slots=True)
class DefenceScore(PlayScore):
    any_heart_probability: float

    @property
    def loss(self) -> float:
        return self.current_risk + self.remaining_risk - DEFENCE_BONUS * self.any_heart_probability


def defended_risks(obs, card, worlds):
    """Estimate the win/heart joint event in the same samples as the V1.5 risks."""
    totals = np.zeros((4, 3))
    hits = 0
    for scenario in worlds:
        winner, hearts, pig = finish_trick(obs, card, scenario)
        totals[winner] += (1, hearts, pig)
        hits += int(winner == obs.seat and hearts > 0)
    risks = tuple(TrickRisk(*map(float, row)) for row in totals / len(worlds))
    return risks, hits / len(worlds)


class PlayingV16(PlayingV15):
    def evaluate(self, observation: PrivateObservation, memory: DealMemory, rng: Random):
        if lone_collector(observation) is None:
            return super().evaluate(observation, memory, rng)
        public = observation.public
        if public.phase != DealPhase.PLAYING or public.current_seat != observation.seat:
            raise ValueError("expected the acting player's observation")
        if public.ruleset.play != RuleSet().play or public.ruleset.scoring != RuleSet().scoring:
            raise ValueError("Rubis V1.6 requires standard play and scoring")
        memory.update(observation)
        seat = observation.seat
        owners = sample_allocations(memory, seat, self.samples, rng)
        # Keep the frozen V1.5 allocation order, seeds and exact last-seat shortcut.
        worlds = ([((), (), ())] if len(public.tricks[-1].plays) == 3 else
                  [world(observation, row, rng) for row in owners[:self.rollouts]])
        scores = []
        for card in sorted(observation.legal_cards, key=CARD_INDEX.__getitem__):
            risks, probability = defended_risks(observation, card, worlds)
            remaining = owners.copy()
            remaining[:, CARD_INDEX[card]] = -1
            h, q = self.risk.estimate(remaining, seat)
            scores.append(DefenceScore(card, risks, seat, float(h.mean()), float(q.mean()), probability))
        return tuple(sorted(scores, key=lambda score: score.loss))


class RubisV16(RubisV15):
    def __init__(self, seed=None, **parameters):
        super().__init__(seed=seed, **parameters)
        self.playing = PlayingV16(self.playing.risk, self.playing.samples, self.playing.rollouts)


def create_strategy(seed=None, **parameters):
    return RubisV16(seed=seed, **parameters)
