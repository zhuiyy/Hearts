"""Information-set search over learned stochastic continuations, no burst trigger."""

import ctypes as ct
from functools import lru_cache
from random import Random
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

from hearts.core.results import SettlementChoice
from hearts.core.rules import RuleSet, PassDirection
from ..rubis_v1.memory import CARD_INDEX, CARDS, DealMemory
from ..rubis_v1.sampling import sample_allocations
from .prepare import DLL

TERMINAL = Path(__file__).parent / "frozen" / "terminal.npz"


@lru_cache(maxsize=1)
def kernel():
    if not DLL.is_file():
        raise RuntimeError("Run python -m hearts.strategies.retard.prepare to build the search kernel.")
    obj = json.loads(TERMINAL.with_name("provenance.json").read_text(encoding="utf-8"))
    if sha256(TERMINAL.read_bytes()).hexdigest() != obj["sha256"][TERMINAL.name]:
        raise ValueError("V1.0 checkpoint checksum mismatch")
    lib = ct.CDLL(str(DLL))
    ptr, u, n = ct.c_void_p, ct.c_uint64, ct.c_int
    lib.search.argtypes = [ptr, ptr, n, ptr, ptr, n, u, ptr, ptr]
    lib.search.restype = None
    lib.pass_candidates.argtypes = [ptr, u, u, ptr, n]
    lib.pass_candidates.restype = None
    with np.load(TERMINAL, allow_pickle=False) as data:
        arrays = (data["weights"], data["reference"])
        if any(a.shape != (4, 64) for a in arrays):
            raise ValueError("Expected four 64-parameter policies per group")
        w = np.ascontiguousarray(np.vstack(arrays), dtype=np.float64)
    if w.shape != (8, 64) or not np.isfinite(w).all():
        raise ValueError("invalid rollout policies")
    w.flags.writeable = False
    return lib, w


def context(obs, passing):
    p = obs.public
    if p.ruleset != RuleSet():
        raise ValueError("Retard is calibrated for the standard rules only")
    x = np.zeros(16, dtype=np.int32)
    x[:6] = [
        obs.seat,
        tuple(PassDirection).index(p.pass_direction) + 1 if p.pass_direction != PassDirection.HOLD else 0,
        *p.scores,
    ]
    x[15] = passing
    for t in p.tricks:
        points = sum(p.ruleset.scoring.points(m.card) for m in t.plays)
        if t.winner is not None:
            x[6 + t.winner] += points
        elif t.plays:
            best = max((m for m in t.plays if m.card.suit == t.lead_suit), key=lambda m: m.card.rank)
            c = CARD_INDEX[best.card]
            x[10:15] = (len(t.plays), c // 13, c, best.seat, points)
    return x


def champion_policy(eq, reference, temperature, strength=1.5):
    """Only tie-break among maximum estimated first-to-100 shares."""
    if not np.isfinite(eq).all() or not np.isfinite(reference).all():
        raise ValueError("non-finite match estimates")
    # Every simulated share is 0, 1, 1/2, 1/3 or 1/4. Ignore float noise only.
    eligible = eq >= eq.max() - 1e-12
    bits = -np.log2(np.clip(reference, 1e-100, 1.0))
    rarity = bits / (bits + 4.0)
    bonus = strength * rarity
    prob = np.zeros_like(eq, dtype=float)
    if temperature:
        logits = bonus[eligible]
        prob[eligible] = np.exp((logits - logits.max()) / temperature)
        prob /= prob.sum()
    else:
        prob[np.argmax(np.where(eligible, bonus, -np.inf))] = 1.0
    return prob, rarity


class Paths:
    strength = 1.5

    def __init__(self, seed=None, worlds=384, temperature=0.12):
        if type(worlds) is not int or not 1 <= worlds <= 8192 or not 0 <= temperature <= 10:
            raise ValueError("invalid search options")
        self.rng = Random(seed)
        self.worlds, self.temp = worlds, temperature
        self.memory = DealMemory()
        self.last = self.rarity = self.reference = None

    def evaluate(self, obs, actions, passing):
        self.memory.update(obs)
        meta = context(obs, passing)
        n = self.worlds
        owners = np.ascontiguousarray(sample_allocations(self.memory, obs.seat, n, self.rng), dtype=np.int8)
        lib, w = kernel()
        results = np.empty((len(actions), n, 2), np.float64)
        reference = np.empty(len(actions), np.float64)
        lib.search(
            w.ctypes.data,
            owners.ctypes.data,
            n,
            meta.ctypes.data,
            actions.ctypes.data,
            len(actions),
            self.rng.getrandbits(64),
            results.ctypes.data,
            reference.ctypes.data,
        )
        eq, rel = results.mean(1).T
        return eq, rel, reference, meta

    def select(self, obs, actions, passing):
        eq, rel, reference, _ = self.evaluate(obs, actions, passing)
        prob, self.rarity = champion_policy(eq, reference, self.temp, self.strength)
        self.reference = reference
        chosen = self.rng.choices(range(len(actions)), weights=prob, k=1)[0]
        self.last = (actions, eq, rel, prob, chosen)
        return int(actions[chosen])

    def choose_pass(self, observation):
        self.memory.reset()
        lib, w = kernel()
        hand = sum(1 << CARD_INDEX[c] for c in observation.hand)
        pool = np.empty(96, np.uint64)
        lib.pass_candidates(w.ctypes.data, hand, self.rng.getrandbits(64), pool.ctypes.data, len(pool))
        options = np.array(list(dict.fromkeys(pool))[:32], np.uint64)
        mask = self.select(observation, options, True)
        return tuple(c for c in observation.hand if mask & (1 << CARD_INDEX[c]))

    def choose_play(self, observation):
        self.last = self.rarity = self.reference = None
        if len(observation.legal_cards) == 1:
            return observation.legal_cards[0]
        options = np.array([1 << CARD_INDEX[c] for c in observation.legal_cards], np.uint64)
        return CARDS[self.select(observation, options, False).bit_length() - 1]

    def choose_settlement(self, observation):
        scores, me = observation.public.scores, observation.seat
        others = [s for i, s in enumerate(scores) if i != me]
        if max(others) >= 74 and scores[me] <= min(others) + 26:
            return SettlementChoice.ADD_TO_OTHERS
        return SettlementChoice.SUBTRACT_SELF


def create_strategy(seed=None, **kwargs):
    return Paths(seed, **kwargs)
