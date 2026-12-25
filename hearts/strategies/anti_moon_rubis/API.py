"""Try for one heart, then avoid further points with Rubis V1."""

from dataclasses import dataclass
from random import Random

import numpy as np

from hearts.core.card import Card, Suit
from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import RuleSet
from hearts.strategies.rubis_v1.API import RubisV1
from hearts.strategies.rubis_v1.memory import CARD_INDEX, DealMemory
from hearts.strategies.rubis_v1.passing_risk import QUEEN_INDEX
from hearts.strategies.rubis_v1.playing import PlayingV1, PlayScore, TrickRisk, current_trick_risks
from hearts.strategies.rubis_v1.sampling import sample_allocations


def has_points(observation: PrivateObservation) -> bool:
    scoring = observation.public.ruleset.scoring
    return any(
        trick.winner == observation.seat and any(scoring.points(play.card) for play in trick.plays)
        for trick in observation.public.tricks
    )


def heart_probability(observation: PrivateObservation, card: Card, owners: np.ndarray,
                      own: TrickRisk) -> float:
    """P(win and capture at least one heart), with V1's legal uniform replies."""
    plays = observation.public.tricks[-1].plays
    if own.win_probability == 0:
        return 0.0
    if card.suit == Suit.HEARTS or any(play.card.suit == Suit.HEARTS for play in plays):
        return own.win_probability
    if len(plays) >= 2:
        # At most one reply remains, so the heart count is a Bernoulli variable.
        return own.hearts

    # We lead the trick so far, and there are no hearts on the table. Subtract
    # P(win without a heart), multiplying within each allocation before averaging.
    cards = np.arange(52)
    candidate = CARD_INDEX[card]
    same_suit = cards // 13 == candidate // 13
    nonheart = cards // 13 != 2
    safe = nonheart & (cards != QUEEN_INDEX)
    below = ~same_suit | (cards < candidate)
    win_without = np.ones(len(owners))
    for offset in range(1, 4 - len(plays)):
        hand = owners == (observation.seat + offset) % 4
        following = hand & same_suit
        legal = np.where(following.any(axis=1, keepdims=True), following, hand)
        if len(observation.public.tricks) == 1:
            legal = np.where((legal & safe).any(axis=1, keepdims=True), legal & safe, legal)
        win_without *= (legal & below & nonheart).sum(axis=1) / legal.sum(axis=1)
    return max(0.0, own.win_probability - float(win_without.mean()))


@dataclass(frozen=True, slots=True)
class AntiMoonScore(PlayScore):
    heart_probability: float

    @property
    def loss(self) -> float:
        # Drop the constant 1 in E[|H - 1|] = E[H] + 1 - 2 P(H >= 1).
        return self.current_risk + self.remaining_risk - 2 * self.heart_probability


class AntiMoonPlaying(PlayingV1):
    def evaluate(self, observation: PrivateObservation, memory: DealMemory, rng: Random) -> tuple[PlayScore, ...]:
        if has_points(observation):
            return super().evaluate(observation, memory, rng)

        public = observation.public
        if public.phase != DealPhase.PLAYING or public.current_seat != observation.seat:
            raise ValueError("Anti-Moon requires the current player's playing observation")
        standard = RuleSet()
        if public.ruleset.play != standard.play or public.ruleset.scoring != standard.scoring:
            raise ValueError("Anti-Moon requires standard Hearts play and scoring rules")
        memory.update(observation)
        seat = observation.seat
        owners = sample_allocations(memory, seat, self.samples, rng)
        scores = []
        for card in sorted(observation.legal_cards, key=CARD_INDEX.__getitem__):
            trick = current_trick_risks(observation, card, owners)
            probability = heart_probability(observation, card, owners, trick[seat])
            remaining = owners.copy()
            remaining[:, CARD_INDEX[card]] = -1
            hearts, pigs = self.risk.estimate(remaining, seat)
            scores.append(AntiMoonScore(card, trick, seat, float(hearts.mean()), float(pigs.mean()), probability))
        return tuple(sorted(scores, key=lambda score: score.loss))


class AntiMoonRubis(RubisV1):
    def __init__(self, seed: int | None = None, **parameters) -> None:
        super().__init__(seed, **parameters)
        self.playing = AntiMoonPlaying(self.playing.risk, self.playing.samples)


def create_strategy(seed: int | None = None, **parameters) -> AntiMoonRubis:
    return AntiMoonRubis(seed, **parameters)
