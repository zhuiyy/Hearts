"""NumPy inference for the frozen 9309524 policy (format 6)."""
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np

TRIPLES = np.array(list(combinations(range(13), 3)))
NORMAL, ATTACK, DEFENSE = range(3)


@dataclass(frozen=True)
class Decision:
    moves: np.ndarray  # One proposal per role, in NORMAL, ATTACK, DEFENSE order.
    scores: np.ndarray
    margins: np.ndarray  # Expected settled points minus mean opponent points.
    ownership: np.ndarray  # Relative seats, zero rows for played cards.

    @property
    def choice(self):
        return self.moves[self.scores.argmax()]


def softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def pass_moves(ids, scores, embedding, readout):
    """Score all 286 triples, including pair and void-suit effects."""
    suits = ids // 13
    removed = np.eye(4, dtype=int)[suits[TRIPLES]].sum(1)
    counts = np.bincount(suits, minlength=4)
    voids = ((removed > 0) & (removed == counts)).sum(1)
    pairs = (removed * (removed - 1) // 2).sum(1)
    scores = scores[:, ids[TRIPLES]].sum(2)
    # Normal and defense share a set embedding. Attack has its own.
    pooled = np.maximum(0, embedding.reshape(13, 2, 8)[TRIPLES].sum(1))
    for role, row in enumerate(scores):
        w = readout.reshape(2, 10)[role % 2]
        row += pooled[:, role % 2] @ w[:8] + voids * w[8] + pairs * w[9]
    return ids[TRIPLES[scores.argmax(1)]]


def expected_margin(points, fraction):
    """Undo the training target's position-dependent range, including moons."""
    own = points[0]
    left = 26 - points.sum()
    others = np.count_nonzero(points[1:])
    danger = not own and others <= 1
    if left:
        low = own if others else -13
        high = max(13 if danger else 0, min(25, own + left))
        effective = low + (high - low) * fraction
    else:
        effective = -13 if own == 26 else 13 if danger else own
    return np.broadcast_to((4 * effective - 26) / 3, fraction.shape)


class Policy:
    def __init__(self):
        with np.load(Path(__file__).with_name("weights.npz"), allow_pickle=False) as data:
            self.weights = dict(data)
        for w in self.weights.values():
            w.flags.writeable = False

    def linear(self, x, name):
        w = self.weights[name + ".weight"]
        # Small single-position matrices. Avoid starting a BLAS thread pool per layer.
        return np.einsum("...i,oi->...o", x, w) + self.weights[name + ".bias"]

    def norm(self, x, name):
        centered = x - x.mean(1, keepdims=True)
        scale = np.sqrt((centered ** 2).mean(1, keepdims=True) + 1e-5 * 64 / 192)
        return centered / scale * self.weights[name + ".weight"] + self.weights[name + ".bias"]

    def mlp(self, x, name):
        h = self.linear(x, name + ".0")
        return self.linear(h / (1 + np.exp(-h)), name + ".2")[..., 0]

    def encode(self, cards, info):
        tokens = self.linear(cards, "card") + self.weights["embedding"]
        tokens = np.vstack((tokens, self.linear(info, "context")))
        for layer in range(8):
            prefix = f"layers.{layer}."
            attn = prefix + "self_attn."
            h = self.norm(tokens, prefix + "norm1")
            qkv = np.einsum("ni,oi->no", h, self.weights[attn + "in_proj_weight"])
            qkv += self.weights[attn + "in_proj_bias"]
            q, k, v = qkv.reshape(53, 3, 8, 24).transpose(1, 2, 0, 3)
            a = softmax((q @ k.swapaxes(1, 2)) * (24 ** -0.5))
            tokens += self.linear((a @ v).transpose(1, 0, 2).reshape(53, 192), attn + "out_proj")
            h = self.linear(self.norm(tokens, prefix + "norm2"), prefix + "linear1")
            tokens += self.linear(np.maximum(0, h), prefix + "linear2")
        return self.norm(tokens, "norm")

    def role_values(self, state, info):
        others = info[1:4]
        gap = info[0] - others.min()
        distance = np.float32(1) - info[:4].max()
        ends = others.max() >= np.float32(.74)
        features = np.array([gap * 4, distance * 4, gap > 0, ends,
                             ends and gap <= np.float32(.26), *((info[0] - others) * 4),
                             distance <= np.float32(.2)], dtype=np.float32)
        x = np.concatenate((state, features))
        values = self.linear(state, "values")[:3]
        attack = "pass_attack" if info[8] else "attack"
        values[ATTACK] += .03 * self.mlp(x, "decisions." + attack)
        values[DEFENSE] += .03 * self.mlp(x, "decisions.defense")
        return values

    def decide(self, cards, info):
        tokens = self.encode(cards, info)
        state = np.concatenate((tokens[-1], info))
        head = self.linear(tokens[:52], "card_head")
        scores = self.linear(tokens[:52], "roles").T
        scores[NORMAL] += head[:, 0]
        scores[ATTACK] += (-1 if info[8] else 1) * (np.arange(52) % 13) / 3
        scores[DEFENSE] += .7 * head[:, 0]
        ids = np.flatnonzero(cards[:, 1])
        if info[8]:
            moves = pass_moves(ids, scores, self.linear(tokens[ids], "set_embed"),
                               self.linear(state, "set_readout"))
        else:
            moves = ids[scores[:, ids].argmax(1)][:, None]

        points = np.rint(info[14:18] * 26).astype(int)
        chosen = tokens[moves].mean(1)
        inputs = np.column_stack((np.broadcast_to(state, (3, state.size)), chosen))
        fraction = 1 / (1 + np.exp(-self.mlp(inputs, "penalty")))
        margins = expected_margin(points, fraction)
        raw = self.mlp(inputs, "strategy.net")
        cap = 26 * min(1., info[:4].max() ** 2) * self.weights["strategy.strength"][0]
        gain = cap * np.tanh(raw - raw[NORMAL]) - margins + margins[NORMAL]
        prior = self.weights["strategy.prior_weight"][0]
        values = self.role_values(state, info)
        # The shared context bias cancels in the difference from normal play.
        route = prior * (values - values[NORMAL]) + (1 - prior) * .00904469 * gain
        if points[1:].any():
            route[ATTACK] = -np.inf
        if points[0] or np.count_nonzero(points) != 1:
            route[DEFENSE] = -np.inf

        ownership = np.zeros((52, 4), dtype=np.float32)
        ownership[:, 0] = cards[:, 0]
        ownership[:, 1:] = cards[:, 7:10]
        ownership[cards[:, 6] > 0] = 0
        unknown = (cards[:, 6] == 0) & ~ownership.any(1)
        prior = info[-12:].reshape(4, 3).repeat(13, axis=0)[unknown]
        with np.errstate(divide="ignore"):
            ownership[unknown, 1:] = softmax(np.log(prior) + .5 * head[unknown, 2:])
        return Decision(moves, route, margins, ownership)


@cache
def policy():
    return Policy()
