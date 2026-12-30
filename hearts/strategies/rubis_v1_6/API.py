"""Reward splitting the points and keep a high heart if the threat can survive."""

from dataclasses import dataclass, field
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
from .certainty import guaranteed_split

EARLY_BONUS = 0.5
DEFENCE_BONUS = 4


def _point_state(obs: PrivateObservation) -> tuple[set[int], bool, int]:
    """Return the point takers, queen status and heart count for settled tricks."""
    takers = set()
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
            takers.add(trick.winner)
    return takers, queen, hearts


def lone_collector(obs: PrivateObservation) -> int | None:
    """Return the opposing sole collector only after the queen's trick is over."""
    takers, queen, hearts = _point_state(obs)
    if queen and hearts < 13 and len(takers) == 1 and obs.seat not in takers:
        return next(iter(takers))
    return None


@dataclass(frozen=True, slots=True)
class DiscardScore(PlayScore):
    gift_probability: float

    @property
    def loss(self) -> float:
        return self.current_risk + self.remaining_risk - EARLY_BONUS * self.gift_probability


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


def _keep_high_heart(
    obs: PrivateObservation, scores: tuple[PlayScore, ...], *, early_ak: bool = True
) -> tuple[PlayScore, ...]:
    """Protect one heart on a discard, restricting early protection to A/K in B2."""
    trick = obs.public.tricks[-1]
    chosen = scores[0].card
    if (len(scores) == 1 or not trick.plays or trick.lead_suit == Suit.HEARTS
            or chosen.suit != Suit.HEARTS):
        return scores
    takers, queen_settled, _ = _point_state(obs)
    if obs.seat in takers or len(takers) > 1:
        return scores
    # With no previous points, whoever takes this heart is still a potential shooter.
    if takers and scores[0].trick_risks[next(iter(takers))].win_probability == 0:
        return scores

    hearts = sorted((s for s in scores if s.card.suit == Suit.HEARTS), key=lambda s: s.card.rank)
    early = early_ak and not queen_settled and not any(
        p.card == QUEEN_OF_SPADES for p in trick.plays
    )
    if early and chosen.rank < 13:
        return scores
    if early and len(hearts) >= 2 and hearts[-2].card.rank == 13:
        # Discarding the ace leaves the king as the highest unplayed heart.
        index = scores.index(hearts[-1])
    elif chosen == hearts[-1].card:
        # With a singleton heart, the next ranked legal card is the best other suit.
        index = scores.index(hearts[-2]) if len(hearts) > 1 else 1
    else:
        return scores
    return (scores[index], *scores[:index], *scores[index + 1:])


def _discard_order(
    obs: PrivateObservation, scores: tuple[PlayScore, ...], takers: set[int], early: bool
) -> tuple[PlayScore, ...]:
    """Let only the actual B2 discard compete with the other suits."""
    trick = obs.public.tricks[-1]
    if not trick.plays or trick.lead_suit == Suit.HEARTS:
        return scores
    hearts = [s for s in scores if s.card.suit == Suit.HEARTS]
    if not hearts:
        return scores

    def base(s: PlayScore) -> tuple[float, int]:
        return s.current_risk + s.remaining_risk, CARD_INDEX[s.card]

    first = min(hearts, key=base)
    proposed = (first, *(s for s in scores if s is not first))
    actual = _keep_high_heart(obs, proposed)[0]
    other = [s for s in scores if s.card.suit != Suit.HEARTS]
    if actual.card.suit == Suit.HEARTS:
        if early:
            probability = 1.0
            if takers:
                probability -= actual.trick_risks[next(iter(takers))].win_probability
            actual = DiscardScore(
                actual.card, actual.trick_risks, actual.seat, actual.remaining_hearts,
                actual.remaining_pig, probability,
            )
        other.append(actual)
    other.sort(key=lambda s: (s.loss, CARD_INDEX[s.card]))
    return (*other, *(s for s in hearts if s.card != actual.card))


class PlayingV16(PlayingV15):
    score_type = DefenceScore
    keep_max = True

    def evaluate(
        self, observation: PrivateObservation, memory: DealMemory, rng: Random
    ) -> tuple[PlayScore, ...]:
        collector = lone_collector(observation)
        if collector is None:
            scores = super().evaluate(observation, memory, rng)
        else:
            scores = self._defended_scores(observation, memory, rng, collector)
        if not self.keep_max:
            return scores

        takers, settled, _ = _point_state(observation)
        if observation.seat in takers or len(takers) > 1 or QUEEN_OF_SPADES in observation.hand:
            return scores
        if collector is not None:
            # A failed rollout is a counterexample. Unanimity alone is not proof.
            for candidate in scores:
                if candidate.break_probability == 1 and guaranteed_split(
                    observation, memory, candidate.card, collector
                ):
                    return (candidate, *(s for s in scores if s is not candidate))
        early = not settled and not any(
            p.card == QUEEN_OF_SPADES for p in observation.public.tricks[-1].plays
        )
        return _discard_order(observation, scores, takers, early)

    def _defended_scores(self, observation, memory, rng, collector):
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
