"""Match-aware play with a learned early-game preference and bounded regret."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from ..retard.API import Paths, TERMINAL, champion_policy

TOL = 1e-12
MATCH_BUDGET = 0.015


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((Path(__file__).parent / "frozen" / "style.json").read_text(encoding="utf-8"))
    if sha256(TERMINAL.read_bytes()).hexdigest() != data["base_sha256"]:
        raise ValueError("V1.1 needs the V1.0 release checkpoint.")
    theta = np.array(data["parameters"], dtype=float)
    if theta.shape != (8,) or not np.isfinite(theta).all():
        raise ValueError("invalid V1.1 style weights")
    theta.flags.writeable = False
    return theta


def features(c, t, lead, high, pot, mine, rare):
    # Keep the training feature order in frozen/style.json.
    rank = (c % 13) / 12
    early = t <= 6
    leads = lead < 0
    follows = c // 13 == lead
    takes = follows and c > high
    cheap = early and mine == 0 and pot <= 2 and c != 49
    return [
        rare,
        rare * early,
        rank * early,
        rank * leads * early,
        cheap and takes,
        cheap and takes and pot > 0,
        early and c // 13 == 2,
        (not leads and not follows and early) * rank,
    ]


def select_distribution(eq, rel, reference, indices, meta, t, budget, temp, theta):
    base, rare = champion_policy(eq, reference, temp)
    best = eq.max()
    gap = best - eq
    # No spending if the next moon could end the match, or in a resolved position.
    if max(meta[2:6]) >= 74 or best <= TOL or best >= 1 - TOL or t >= 10 or temp == 0:
        return base, rare
    exact = gap <= TOL
    cap = min(budget, 0.003 if t <= 6 else 0.0015)
    visible = int(meta[6 + meta[0]])
    lead = int(meta[11]) if meta[10] else -1
    high = int(meta[12]) if meta[10] else -1
    x = np.array(
        [features(c, t, lead, high, int(meta[14]), visible, r) for c, r in zip(indices, rare)], float
    )
    # Additional candidates must be unusual or offer a small early lead.
    # No paying extra to claim a trick that already contains the spade queen.
    optional = (gap <= cap + TOL) & (rel >= rel[exact].max() - 0.6) & (meta[14] < 13)
    optional &= (rare > rare[exact].max() + 0.04) | (x[:, 5] > 0)
    ok = exact | optional
    z = (1.5 * rare + temp * (x @ theta) - 70 * gap) / temp
    p = np.zeros_like(eq)
    p[ok] = np.exp(z[ok] - z[ok].max())
    p /= p.sum()
    return p, rare


class Style(Paths):
    def __init__(self, seed=None, worlds=384, temperature=0.12):
        super().__init__(seed, worlds, temperature)
        self.theta = parameters()
        self.budget = MATCH_BUDGET
        self.deal = None

    def start(self, obs):
        n = obs.public.deal_number
        if n == 1 and self.deal != 1:
            self.budget = MATCH_BUDGET
        self.deal = n

    def select(self, obs, actions, passing):
        self.start(obs)
        if passing:
            return super().select(obs, actions, True)
        eq, rel, ref, meta = self.evaluate(obs, actions, False)
        ids = [int(m).bit_length() - 1 for m in actions]
        p, self.rarity = select_distribution(
            eq, rel, ref, ids, meta, len(obs.public.tricks), self.budget, self.temp, self.theta
        )
        self.reference = ref
        i = self.rng.choices(range(len(actions)), weights=p, k=1)[0]
        self.budget = max(0.0, self.budget - (eq.max() - eq[i]))
        self.last = actions, eq, rel, p, i
        return int(actions[i])


def create_strategy(seed=None, **kwargs):
    return Style(seed, **kwargs)
