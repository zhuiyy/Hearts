"""Factor the unchanged V1 passing objective by suit and sent-card counts."""

from itertools import combinations

import numpy as np

from ..rubis_v1.memory import CARD_INDEX, CARDS
from ..rubis_v1.passing import PassingV1, _Scenarios
from ..rubis_v1.passing_risk import QUEEN_INDEX
from hearts.core.rules import RuleSet


class FastPassing(PassingV1):
    def choose_pass(self, observation, seed):
        # The optimized opening masks below are specific to standard rules.
        if observation.public.ruleset != RuleSet.standard():
            return super().choose_pass(observation, seed)
        original = tuple(sorted(CARD_INDEX[c] for c in observation.hand))
        scenarios = _Scenarios(original, self.incoming_samples, self.allocations_per_incoming, seed)
        passed = list(combinations(original, 3))
        losses = self.losses(original, passed, scenarios)
        return tuple(CARDS[i] for i in passed[int(np.argmin(losses))])

    def losses(self, original, passed, scenarios):
        kept = np.array([[c for c in original if c not in triple] for triple in passed])
        size, outer = len(kept), len(scenarios.incoming)
        hands = np.empty((size, outer, 13), dtype=np.int64)
        hands[:, :, :10] = kept[:, None, :]
        hands[:, :, 10:] = scenarios.incoming
        flat = hands.reshape(-1, 13)
        h, q = self.risk.estimate(flat)
        ordinary = h + 13 * q
        clubs = flat < 13
        penalty = np.where(clubs, self.risk.first_penalty[flat], 0.)
        allowed = np.where((flat == 0).any(axis=1, keepdims=True), flat == 0, clubs)
        safe = ((flat < 26) | (flat >= 39)) & (flat != QUEEN_INDEX)
        allowed |= ~clubs.any(axis=1, keepdims=True) & (safe | ~safe.any(axis=1, keepdims=True))
        opening = np.where(allowed, np.maximum(ordinary - penalty, 0.), 0.).max(axis=1)
        opening = opening.reshape(size, outer).mean(axis=1)

        sent = np.zeros((size, 52), dtype=np.int16)
        sent[np.arange(size)[:, None], passed] = 1
        grouped = sent.reshape(size, 4, 13)
        counts = grouped.sum(axis=-1)
        lower = (grouped.cumsum(axis=2) - grouped).reshape(size, 52)
        original_counts = np.bincount(np.array(original) // 13, minlength=4)
        incoming_counts = np.stack([(scenarios.incoming // 13 == s).sum(axis=1) for s in range(4)], axis=1)
        # All triples with the same four counts have identical void rewards.
        patterns, inverse = np.unique(counts, axis=0, return_inverse=True)
        voids = []
        for pattern in patterns:
            own = original_counts - pattern + incoming_counts
            ext = np.maximum(scenarios.recipient_counts + pattern.astype(np.int16), scenarios.other_max_counts)
            diff = np.maximum(ext - own[:, None, :].astype(np.int16), 0).sum(axis=2)
            voids.append(np.clip(diff - (own[:, 0] == 0)[:, None], 0, 12).mean())

        # For one card the control probability depends only on how many
        # cards were sent in its suit and how many of those are lower.
        control = np.zeros((4, 4, outer, 52), dtype=np.float32)
        for n in range(4):
            denom = np.repeat(scenarios.recipient_counts + n, 13, axis=2)
            for below in range(n + 1):
                prob = np.divide(scenarios.recipient_lower + below, denom,
                                 where=denom > 0, out=np.ones_like(scenarios.other_controls))
                control[n, below] = (prob * scenarios.other_controls).mean(axis=1)
        row = np.arange(size)[:, None, None]
        g = control[counts[row, hands // 13], lower[row, hands], np.arange(outer)[None, :, None], hands]
        anti = (g * self.risk.point_given_win[hands]).max(axis=2).mean(axis=1)
        weights = self.weights
        return (weights.hearts * h.sum(axis=1).reshape(size, outer).mean(axis=1)
                + weights.pig * q.sum(axis=1).reshape(size, outer).mean(axis=1)
                - weights.void * np.asarray(voids)[inverse.ravel()]
                - weights.anti_moon * anti - weights.opening * opening)
