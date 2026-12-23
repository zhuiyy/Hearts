"""Greedy V1 Playing: conditional current-trick risk plus remaining-hand risk."""

from dataclasses import dataclass
from random import Random

import numpy as np

from hearts.core.card import Card
from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import RuleSet

from .memory import CARD_INDEX, DealMemory
from .playing_risk import PlayingRiskTable
from .sampling import sample_allocations
from .passing_risk import QUEEN_INDEX


@dataclass(frozen=True, slots=True)
class TrickRisk:
    win_probability: float
    hearts: float
    pig: float

    @property
    def penalty(self) -> float:
        return self.hearts + 13 * self.pig


@dataclass(frozen=True, slots=True)
class PlayScore:
    card: Card
    trick_risks: tuple[TrickRisk, ...]
    seat: int
    remaining_hearts: float
    remaining_pig: float

    @property
    def current_risk(self) -> float:
        return self.trick_risks[self.seat].penalty

    @property
    def remaining_risk(self) -> float:
        return self.remaining_hearts + 13 * self.remaining_pig

    @property
    def loss(self) -> float:
        return self.current_risk + self.remaining_risk


def current_trick_risks(observation: PrivateObservation, candidate: Card, owners: np.ndarray) -> tuple[TrickRisk, ...]:
    """Exact legal-Random continuation expectation on every sampled allocation.

    Standard rules make later legal sets independent of earlier replies once
    the lead suit is fixed. The potential winning cards partition all replies.
    """
    trick = observation.public.tricks[-1]
    seat = observation.seat
    played = tuple((play.seat, CARD_INDEX[play.card]) for play in trick.plays) + ((seat, CARD_INDEX[candidate]),)
    lead = played[0][1] // 13
    fixed_winner, fixed_high = max((play for play in played if play[1] // 13 == lead),
                                   key=lambda play: play[1])
    base_hearts = sum(26 <= card < 39 for _, card in played)
    base_pig = any(card == QUEEN_INDEX for _, card in played)
    future = tuple((trick.leader + offset) % 4 for offset in range(len(played), 4))
    samples = len(owners)
    if not future:
        return tuple(TrickRisk(float(player == fixed_winner),
                               float(base_hearts if player == fixed_winner else 0),
                               float(base_pig if player == fixed_winner else 0)) for player in range(4))

    cards = np.arange(52)
    lead_mask = cards // 13 == lead
    hand = owners[:, None, :] == np.array(future)[None, :, None]
    following = hand & lead_mask
    legal = np.where(following.any(axis=-1, keepdims=True), following, hand)
    if len(observation.public.tricks) == 1:
        # First-trick restrictions only apply to void players; under the
        # standard rules a follower cannot have a penalty card in clubs.
        safe = legal & ~((cards >= 26) & (cards < 39) | (cards == QUEEN_INDEX))
        legal = np.where(safe.any(axis=-1, keepdims=True), safe, legal)
    options = legal.sum(axis=-1, keepdims=True)
    if np.any(options == 0):
        raise ValueError("sampled future player has no legal action")
    probabilities = legal / options
    thresholds = np.arange(lead * 13, (lead + 1) * 13)
    allowable = ~lead_mask[None, :] | (cards[None, :] <= thresholds[:, None])
    # Each row is one possible winning rank. q, h and p are unconditional
    # probabilities/counts from a single reply that cannot beat that rank.
    q = probabilities @ allowable.T
    h = probabilities @ (allowable & ((cards >= 26) & (cards < 39))).T
    p = probabilities @ (allowable & (cards == QUEEN_INDEX)).T
    results = np.zeros((4, 3))

    def combine(excluded: int | None, initial_hearts, initial_pig):
        win = np.ones((samples, 13))
        hearts = np.broadcast_to(initial_hearts, win.shape).astype(float, copy=True)
        pigs = np.broadcast_to(initial_pig, win.shape).astype(float, copy=True)
        for index in range(len(future)):
            if index != excluded:
                hearts = hearts * q[:, index] + win * h[:, index]
                pigs = pigs * q[:, index] + win * p[:, index]
                win = win * q[:, index]
        return win, hearts, pigs

    rank = fixed_high % 13
    fixed = combine(None, base_hearts, base_pig)
    results[fixed_winner] = [values[:, rank].mean() for values in fixed]
    for index, player in enumerate(future):
        winning_card = probabilities[:, index, thresholds].copy()
        winning_card[:, :rank + 1] = 0
        values = combine(index, base_hearts + (lead == 2), base_pig + (thresholds == QUEEN_INDEX))
        results[player] = [(value * winning_card).sum(axis=1).mean() for value in values]
    return tuple(TrickRisk(*map(float, row)) for row in results)


class PlayingV1:
    def __init__(self, risk: PlayingRiskTable, samples: int = 256) -> None:
        if samples <= 0:
            raise ValueError("sample count must be positive")
        self.risk = risk
        self.samples = samples

    def evaluate(self, observation: PrivateObservation, memory: DealMemory, rng: Random) -> tuple[PlayScore, ...]:
        public = observation.public
        if public.phase != DealPhase.PLAYING or public.current_seat != observation.seat:
            raise ValueError("Playing V1 requires the current player's playing observation")
        standard = RuleSet()
        if public.ruleset.play != standard.play or public.ruleset.scoring != standard.scoring:
            raise ValueError("Playing V1 is calibrated for standard Hearts play and scoring rules")
        memory.update(observation)
        owners = sample_allocations(memory, observation.seat, self.samples, rng)
        scores = []
        for card in sorted(observation.legal_cards, key=CARD_INDEX.__getitem__):
            trick = current_trick_risks(observation, card, owners)
            remaining = owners.copy()
            remaining[:, CARD_INDEX[card]] = -1
            hearts, pigs = self.risk.estimate(remaining, observation.seat)
            scores.append(PlayScore(card, trick, observation.seat, float(hearts.mean()), float(pigs.mean())))
        return tuple(sorted(scores, key=lambda score: score.loss))
