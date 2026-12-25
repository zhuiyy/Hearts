"""Moon-specific control and opening terms on V1's shared passing scenarios."""

import numpy as np

from hearts.core.rules import RuleSet
from hearts.strategies.rubis_v1.memory import CARDS
from hearts.strategies.rubis_v1.passing import (
    PassingScore, PassingV1, PassingWeights, _Scenarios, opening_legal_cards,
)
from hearts.strategies.rubis_v1.passing_risk import PassingRiskTable


def _heart_control(hands: np.ndarray, passed: tuple[int, ...], scenarios: _Scenarios,
                   recipient_counts: np.ndarray) -> float:
    """Average the sum of g(b) for up to three highest hearts in each hand."""
    top = np.sort(np.where(hands // 13 == 2, hands, -1), axis=1)[:, -3:]
    # Missing hearts are masked out after the lookup.
    keys = (scenarios.outer_index, scenarios.inner_index, np.maximum(top, 0)[:, None, :])
    sent_hearts = np.array([card for card in passed if card // 13 == 2], dtype=int)
    sent_lower = (sent_hearts < top[:, :, None]).sum(axis=-1)
    lower = scenarios.recipient_lower[keys] + sent_lower[:, None, :]
    counts = recipient_counts[:, :, 2, None]
    control = np.divide(lower, counts, where=counts > 0, out=np.ones_like(lower, dtype=np.float32))
    g = (control * scenarios.other_controls[keys]).mean(axis=1)
    return float(np.where(top >= 0, g, 0).sum(axis=1).mean())


class MoonPassing(PassingV1):
    def __init__(self, risk: PassingRiskTable, incoming_samples: int = 128,
                 allocations_per_incoming: int = 64) -> None:
        weights = PassingWeights(hearts=-1, pig=-13, void=0.25, anti_moon=2, opening=-1)
        super().__init__(risk, weights, incoming_samples, allocations_per_incoming)

    def _score(self, original: tuple[int, ...], passed: tuple[int, ...], scenarios: _Scenarios,
               rules: RuleSet) -> PassingScore:
        kept = tuple(card for card in original if card not in passed)
        n = len(scenarios.incoming)
        hands = np.concatenate((np.broadcast_to(kept, (n, 10)), scenarios.incoming), axis=1)
        suits = hands // 13
        card_hearts, card_pigs = self.risk.estimate(hands)
        hearts = float(card_hearts.sum(axis=1).mean())
        pigs = float(card_pigs.sum(axis=1).mean())

        # The three passed cards belong to the recipient in every allocation.
        sent_counts = np.bincount(np.asarray(passed) // 13, minlength=4)
        recipient_counts = scenarios.recipient_counts + sent_counts
        hand_counts = np.stack([(suits == suit).sum(axis=1) for suit in range(4)], axis=1)
        external_max = np.maximum(recipient_counts, scenarios.other_max_counts)
        potential = np.maximum(external_max - hand_counts[:, None, :], 0).sum(axis=-1)
        void = float(np.clip(potential - (hand_counts[:, 0] == 0)[:, None], 0, 12).mean())
        control = _heart_control(hands, passed, scenarios, recipient_counts)

        ordinary = card_hearts + rules.scoring.queen_spades_points * card_pigs
        first = np.where(suits == 0, self.risk.first_penalty[hands], 0.0)
        savings = np.maximum(ordinary - first, 0.0)
        minimums = []
        for row, values in zip(hands, savings, strict=True):
            hand = tuple(CARDS[i] for i in row)
            legal = set(opening_legal_cards(hand, rules))
            minimums.append(min(value for card, value in zip(hand, values, strict=True) if card in legal))
        opening = float(np.mean(minimums))

        # PassingScore.anti_moon stores A for both strategies. Here A is heart control.
        w = self.weights
        loss = w.hearts * hearts + w.pig * pigs - w.void * void - w.anti_moon * control - w.opening * opening
        return PassingScore(tuple(CARDS[i] for i in passed), hearts, pigs, void, control, opening, loss)
