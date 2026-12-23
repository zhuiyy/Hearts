"""Rubis V1's ordinary-avoidance Passing evaluator."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from hearts.core.card import Card, TWO_OF_CLUBS
from hearts.core.observation import DealPhase, PrivateObservation
from hearts.core.rules import PassDirection, PlayContext, RuleSet
from hearts.core.trick import CardPlay, TrickRecord

from .memory import CARDS, CARD_INDEX
from .passing_risk import PassingRiskTable


@dataclass(frozen=True, slots=True)
class PassingWeights:
    hearts: float = 1.0
    pig: float = 13.0
    void: float = 0.25
    anti_moon: float = 2.0
    opening: float = 1.0


@dataclass(frozen=True, slots=True)
class PassingScore:
    cards: tuple[Card, ...]
    hearts: float
    pig: float
    void: float
    anti_moon: float
    opening: float
    loss: float


class _Scenarios:
    """Common possible received cards and unknown allocations for all candidates."""

    def __init__(self, original: tuple[int, ...], incoming_samples: int, allocations: int, seed: int) -> None:
        if incoming_samples <= 0 or allocations <= 0:
            raise ValueError("scenario counts must be positive")
        rng = np.random.default_rng(seed)
        outside = np.array(sorted(set(range(52)) - set(original)), dtype=np.int64)
        self.incoming = np.empty((incoming_samples, 3), dtype=np.int64)
        masks = np.zeros((incoming_samples, allocations, 3, 52), dtype=bool)
        inner = np.arange(allocations)[:, None]
        for index in range(incoming_samples):
            shuffled = rng.permutation(outside)
            self.incoming[index] = shuffled[:3]
            # Recipient is opponent 0. Its 10 unknown slots are supplemented by
            # the candidate's 3 known outgoing cards; the others have 13 slots.
            permutations = rng.permuted(np.broadcast_to(shuffled[3:], (allocations, 36)), axis=1)
            masks[index, inner, 0, permutations[:, :10]] = True
            masks[index, inner, 1, permutations[:, 10:23]] = True
            masks[index, inner, 2, permutations[:, 23:]] = True
        grouped = masks.reshape(incoming_samples, allocations, 3, 4, 13)
        counts = grouped.sum(axis=-1, dtype=np.int16)
        lower = np.cumsum(grouped, axis=-1, dtype=np.int16) - grouped
        self.recipient_counts = counts[:, :, 0]
        self.recipient_lower = lower[:, :, 0].reshape(incoming_samples, allocations, 52)
        self.other_max_counts = counts[:, :, 1:].max(axis=2)
        other_counts = counts[:, :, 1:, :, None]
        other_lower = lower[:, :, 1:]
        ratios = np.divide(other_lower, other_counts, where=other_counts > 0,
                           out=np.ones(other_lower.shape, dtype=np.float32))
        self.other_controls = ratios.prod(axis=2).reshape(incoming_samples, allocations, 52)
        self.outer_index = np.arange(incoming_samples)[:, None, None]
        self.inner_index = np.arange(allocations)[None, :, None]


_FIRST_LEAD = PlayContext(1, TrickRecord(0, ()), False)
_FIRST_FOLLOW = PlayContext(1, TrickRecord(0, (CardPlay(0, TWO_OF_CLUBS),)), False)


def opening_legal_cards(hand: tuple[Card, ...], rules: RuleSet) -> tuple[Card, ...]:
    context = _FIRST_LEAD if TWO_OF_CLUBS in hand else _FIRST_FOLLOW
    return rules.get_legal_cards(hand, context)


class PassingV1:
    """Evaluate all 286 candidates, with shared conditional card simulations."""

    def __init__(
        self, risk: PassingRiskTable, weights: PassingWeights = PassingWeights(),
        incoming_samples: int = 128, allocations_per_incoming: int = 64,
    ) -> None:
        self.risk = risk
        self.weights = weights
        self.incoming_samples = incoming_samples
        self.allocations_per_incoming = allocations_per_incoming

    def _score(self, original: tuple[int, ...], passed: tuple[int, ...], scenarios: _Scenarios,
               rules: RuleSet) -> PassingScore:
        kept = tuple(card for card in original if card not in passed)
        outer = len(scenarios.incoming)
        hands = np.concatenate((np.broadcast_to(kept, (outer, 10)), scenarios.incoming), axis=1)
        suits = hands // 13
        hand_masks = np.zeros((outer, 52), dtype=bool)
        hand_masks[np.arange(outer)[:, None], hands] = True
        hand_counts = hand_masks.reshape(outer, 4, 13).sum(axis=-1, dtype=np.int16)
        card_hearts, card_pigs = self.risk.estimate(hands)
        hearts = float(card_hearts.sum(axis=1).mean())
        pigs = float(card_pigs.sum(axis=1).mean())

        passed_mask = np.zeros(52, dtype=bool)
        passed_mask[list(passed)] = True
        passed_grouped = passed_mask.reshape(4, 13)
        sent_counts = passed_grouped.sum(axis=1, dtype=np.int16)
        sent_lower = (np.cumsum(passed_grouped, axis=1, dtype=np.int16) - passed_grouped).ravel()
        recipient_counts = scenarios.recipient_counts + sent_counts
        external_max = np.maximum(recipient_counts, scenarios.other_max_counts)
        potential_voids = np.maximum(external_max - hand_counts[:, None, :], 0).sum(axis=-1)
        # Opening relief accounts for one immediate discard when completely void in clubs.
        void = float(np.clip(potential_voids - (hand_counts[:, 0] == 0)[:, None], 0, 12).mean())

        selected_cards = hands[:, None, :]
        recipient_lower = scenarios.recipient_lower[scenarios.outer_index, scenarios.inner_index, selected_cards]
        recipient_lower = recipient_lower + sent_lower[hands][:, None, :]
        recipient_same_suit = recipient_counts[scenarios.outer_index, scenarios.inner_index, suits[:, None, :]]
        recipient_control = np.divide(recipient_lower, recipient_same_suit, where=recipient_same_suit > 0,
                                      out=np.ones(recipient_lower.shape, dtype=np.float32))
        other_control = scenarios.other_controls[scenarios.outer_index, scenarios.inner_index, selected_cards]
        # Average the product over hidden allocations BEFORE choosing the best own card.
        g = (recipient_control * other_control).mean(axis=1)
        anti_moon = float((g * self.risk.point_given_win[hands]).max(axis=1).mean())

        ordinary_risk = card_hearts + rules.scoring.queen_spades_points * card_pigs
        first_risk = np.where(suits == 0, self.risk.first_penalty[hands], 0.0)
        savings = np.maximum(ordinary_risk - first_risk, 0.0)
        opening_savings = np.empty(outer, dtype=float)
        for index, hand_indices in enumerate(hands):
            hand = tuple(CARDS[card] for card in hand_indices)
            legal = set(opening_legal_cards(hand, rules))
            opening_savings[index] = max(value for card, value in zip(hand, savings[index], strict=True) if card in legal)
        opening = float(opening_savings.mean())

        w = self.weights
        loss = w.hearts * hearts + w.pig * pigs - w.void * void - w.anti_moon * anti_moon - w.opening * opening
        return PassingScore(tuple(CARDS[card] for card in passed), hearts, pigs, void, anti_moon, opening, loss)

    def evaluate(self, observation: PrivateObservation, seed: int) -> tuple[PassingScore, ...]:
        public = observation.public
        if public.phase != DealPhase.PASSING or public.pass_direction == PassDirection.HOLD:
            raise ValueError("Passing V1 requires a passing observation")
        standard = RuleSet()
        rules = public.ruleset
        if rules.passing.pass_count != 3 or rules.play != standard.play or rules.scoring != standard.scoring:
            raise ValueError("Passing V1 is calibrated for the standard three-card Hearts rules")
        original = tuple(sorted(CARD_INDEX[card] for card in observation.hand))
        if len(original) != 13 or len(set(original)) != 13:
            raise ValueError("passing requires thirteen distinct cards")
        scenarios = _Scenarios(original, self.incoming_samples, self.allocations_per_incoming, seed)
        results = [self._score(original, passed, scenarios, rules) for passed in combinations(original, 3)]
        # Combinations arrive in fixed card order, so stable sorting resolves ties reproducibly.
        return tuple(sorted(results, key=lambda item: item.loss))

    def choose_pass(self, observation: PrivateObservation, seed: int) -> tuple[Card, ...]:
        return self.evaluate(observation, seed)[0].cards
