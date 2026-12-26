"""Reward splitting the points and keep a high heart if the threat can survive."""

from dataclasses import dataclass, field
from itertools import product
from random import Random

import numpy as np

from hearts.core.card import QUEEN_OF_SPADES, Suit
from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import RuleSet
from ..rubis_v1.memory import CARDS, CARD_INDEX, DealMemory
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
    break_probability: float = field(kw_only=True)

    @property
    def loss(self) -> float:
        return self.current_risk + self.remaining_risk - DEFENCE_BONUS * self.break_probability


class OwnHeartScore(DefenceScore):
    """Second-round V1.6 scoring for the frozen E06 policies."""

    __slots__ = ()

    @property
    def loss(self) -> float:
        return self.current_risk + self.remaining_risk - DEFENCE_BONUS * self.any_heart_probability


def defended_risks(obs, card, worlds, collector):
    """Count each positive trick once, including hearts taken by a third seat."""
    totals = np.zeros((4, 3))
    own = breaks = 0
    for scenario in worlds:
        winner, hearts, pig = finish_trick(obs, card, scenario)
        totals[winner] += (1, hearts, pig)
        if hearts > 0:
            own += winner == obs.seat
            breaks += winner != collector
    risks = tuple(TrickRisk(*map(float, row)) for row in totals / len(worlds))
    return risks, own / len(worlds), breaks / len(worlds)


def _can_complete(owners: dict[int, int], capacities: list[int]) -> bool:
    # Hall's condition for the unplayed cards and the four seats' remaining slots.
    if not all(owners.values()):
        return False
    for subset in range(1, 15):
        slots = sum(n for seat, n in enumerate(capacities) if subset & (1 << seat))
        if sum(not (mask & ~subset) for mask in owners.values()) > slots:
            return False
    return True


def _collector_can_win(obs: PrivateObservation, memory: DealMemory, collector: int) -> bool:
    """Check legal continuations of a discard using only the acting seat's information."""
    trick = obs.public.tricks[-1]
    top = max((p for p in trick.plays if p.card.suit == trick.lead_suit),
              key=lambda p: p.card.rank)
    later = [(obs.seat + j) % 4 for j in range(1, 4 - len(trick.plays))]
    if collector not in later and top.seat != collector:
        return False
    if not later:
        return True

    owners = {i: mask for i, mask in enumerate(memory.possible_owners) if mask}
    suit = [i for i in owners if CARDS[i].suit == trick.lead_suit]
    # At most two players are left. None represents a void, regardless of discard.
    options = []
    for seat in later:
        cards = [i for i in suit if owners[i] & (1 << seat)]
        if seat == collector:
            options.append([i for i in cards if CARDS[i].rank > top.card.rank])
        else:
            options.append([None, *cards])
    for replies in product(*options):
        played = {seat: i for seat, i in zip(later, replies) if i is not None}
        if len(set(played.values())) != len(played):
            continue
        ranks = {seat: CARDS[i].rank for seat, i in played.items()}
        ranks[top.seat] = top.card.rank
        if max(ranks, key=ranks.get) != collector:
            continue
        possible = owners.copy()
        for seat, card in zip(later, replies):
            if card is None:
                for i in suit:
                    possible[i] &= ~(1 << seat)
            else:
                possible[card] = 1 << seat
        if _can_complete(possible, memory.remaining_counts):
            return True
    return False


def _keep_high_heart(obs, memory, collector, scores):
    trick = obs.public.tricks[-1]
    chosen = scores[0]
    if (not trick.plays or trick.lead_suit == Suit.HEARTS or chosen.card.suit != Suit.HEARTS):
        return
    hearts = sorted((s for s in scores if s.card.suit == Suit.HEARTS), key=lambda s: s.card.rank)
    if len(hearts) < 2 or chosen != hearts[-1]:
        return
    # Unanimous sampled replies alone cannot establish that a split is guaranteed.
    if chosen.break_probability < 1 or _collector_can_win(obs, memory, collector):
        scores.insert(0, scores.pop(scores.index(hearts[-2])))


class PlayingV16(PlayingV15):
    score_type = DefenceScore
    keep_max = True

    def evaluate(self, observation: PrivateObservation, memory: DealMemory, rng: Random):
        collector = lone_collector(observation)
        if collector is None:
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
            risks, own, split = defended_risks(observation, card, worlds, collector)
            remaining = owners.copy()
            remaining[:, CARD_INDEX[card]] = -1
            h, q = self.risk.estimate(remaining, seat)
            scores.append(self.score_type(
                card, risks, seat, float(h.mean()), float(q.mean()), own, break_probability=split
            ))
        scores.sort(key=lambda score: score.loss)
        if self.keep_max:
            _keep_high_heart(observation, memory, collector, scores)
        return tuple(scores)


class SplitOnlyPlaying(PlayingV16):
    """Third-round V1.6 A, without the discard rule."""

    keep_max = False


class OwnHeartPlaying(SplitOnlyPlaying):
    score_type = OwnHeartScore


class RubisV16(RubisV15):
    def __init__(self, seed=None, *, own_only: bool = False, keep_max: bool = True, **parameters):
        super().__init__(seed=seed, **parameters)
        playing = PlayingV16 if keep_max else SplitOnlyPlaying
        if own_only:
            playing = OwnHeartPlaying
        self.playing = playing(self.playing.risk, self.playing.samples, self.playing.rollouts)


def create_strategy(seed=None, **parameters):
    return RubisV16(seed=seed, **parameters)
