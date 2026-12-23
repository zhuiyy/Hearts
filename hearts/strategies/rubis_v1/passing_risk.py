"""E01 card risk, reduced by the exchange-complete hand's structure."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hearts.evaluation.display import format_card

from .e01_report import outcome_bins
from .memory import CARDS


GENERAL_SHAPE = (52, 14, 13, 11)
CLUB_SHAPE = (13, 14, 13, 2, 11)
HIGH_SPADE_SHAPE = (3, 14, 11, 2, 4, 11)
QUEEN_INDEX = 49
MIN_SAMPLES = 1000


def _accumulate(target: np.ndarray, keys: tuple[np.ndarray, ...]) -> None:
    indices = np.ravel_multi_index(keys, target.shape)
    target += np.bincount(indices.ravel(), minlength=target.size).reshape(target.shape)


def reduce_chunk(rows: np.ndarray, general: np.ndarray, clubs: np.ndarray, high_spades: np.ndarray) -> None:
    if len(rows) % 52:
        raise ValueError("a chunk must contain complete deals")
    deals = len(rows) // 52
    cards = rows["card"].reshape(deals, 52).astype(np.int64)
    # Positive X[C] is the acting player's seat+1. As no cards transfer during
    # play, these action records reconstruct the exchange-complete hands.
    seats = rows["X"][np.arange(len(rows)), rows["card"]].reshape(deals, 52).astype(np.int64) - 1
    deal_indices = np.arange(deals)[:, None]
    if np.any((seats < 0) | (seats >= 4)) or np.any(np.sort(cards, axis=1) != np.arange(52)):
        raise ValueError("invalid full-deal card ownership")
    ownership = np.empty((deals, 52), dtype=np.uint8)
    ownership[deal_indices, cards] = seats
    hand_masks = (ownership[:, None, :] == np.arange(4)[None, :, None]).reshape(deals, 4, 4, 13)
    lengths = hand_masks.sum(axis=-1)
    if not np.all(lengths.sum(axis=-1) == 13):
        raise ValueError("each reconstructed hand must have 13 cards")
    lower_counts = np.cumsum(hand_masks, axis=-1) - hand_masks
    suits, ranks = cards // 13, cards % 13
    k = lengths[deal_indices, seats, suits]
    lower = lower_counts[deal_indices, seats, suits, ranks]
    outcomes = outcome_bins(rows).reshape(deals, 52)
    _accumulate(general, (cards, k, lower, outcomes))

    has_c2 = ownership[:, 0, None] == seats
    mask = suits == 0
    _accumulate(clubs, (cards[mask], k[mask], lower[mask], has_c2[mask].astype(np.int64), outcomes[mask]))

    # For SQ/SK/SA distinguish the ten cards below SQ from the high spades.
    low_counts = hand_masks[:, :, 3, :10].sum(axis=-1)
    low_spades = low_counts[deal_indices, seats]
    has_queen = ownership[:, QUEEN_INDEX, None] == seats
    nonspade_voids = (lengths[:, :, :3] == 0).sum(axis=-1)[deal_indices, seats]
    mask = cards >= QUEEN_INDEX
    _accumulate(high_spades, (cards[mask] - QUEEN_INDEX, k[mask], low_spades[mask],
                              has_queen[mask].astype(np.int64), nonspade_voids[mask], outcomes[mask]))


def _risk(histograms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = histograms.sum(axis=-1)
    joint = histograms[..., 1:].reshape(*histograms.shape[:-1], 5, 2)
    hearts = np.sum(joint * np.arange(5).reshape(5, 1), axis=(-2, -1))
    pigs = joint[..., 1].sum(axis=-1)
    rh = np.divide(hearts, n, where=n > 0, out=np.zeros(n.shape, dtype=float))
    rq = np.divide(pigs, n, where=n > 0, out=np.zeros(n.shape, dtype=float))
    return n, rh, rq


def _write_table(path: Path, general: np.ndarray, clubs: np.ndarray, high_spades: np.ndarray) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("view", "card", "suit_count", "lower_count", "has_c2", "low_spades",
                         "has_sq", "nonspade_voids", "samples", "expected_hearts", "p_catch_pig", "expected_penalty"))
        for view, histograms in (("general", general), ("clubs", clubs), ("high_spades", high_spades)):
            n, rh, rq = _risk(histograms)
            for position in np.argwhere(n > 0):
                index = tuple(position)
                if view == "general":
                    card, k, lower = index
                    fields = (format_card(CARDS[card]), k, lower, "", "", "", "")
                elif view == "clubs":
                    card, k, lower, has_c2 = index
                    fields = (format_card(CARDS[card]), k, lower, has_c2, "", "", "")
                else:
                    card, k, low_spades, has_sq, voids = index
                    fields = (format_card(CARDS[card + QUEEN_INDEX]), k, "", "", low_spades, has_sq, voids)
                writer.writerow((view, *fields, int(n[index]), rh[index], rq[index], rh[index] + 13 * rq[index]))


def build(experiment: Path) -> Path:
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    directory = experiment / f"summary_{manifest['deals']:09d}"
    general = np.zeros(GENERAL_SHAPE, dtype=np.int64)
    clubs = np.zeros(CLUB_SHAPE, dtype=np.int64)
    high_spades = np.zeros(HIGH_SPADE_SHAPE, dtype=np.int64)
    for chunk in manifest["chunks"]:
        with np.load(experiment / chunk["path"], allow_pickle=False) as archive:
            rows = archive["records"]
        reduce_chunk(rows, general, clubs, high_spades)

    # Cross-check every marginal count against the already verified E01 report.
    with np.load(directory / "conditional_histograms.npz", allow_pickle=False) as archive:
        histogram = archive["counts"]
    marginal = histogram.sum(axis=(1, 2, 3))
    if not np.array_equal(general.sum(axis=(1, 2)), marginal):
        raise ValueError("hand reductions do not match E01 marginal counts")
    if not np.array_equal(clubs.sum(axis=3), general[:13]):
        raise ValueError("club reductions do not match general counts")
    if not np.array_equal(high_spades.sum(axis=(1, 2, 3, 4)), marginal[QUEEN_INDEX:]):
        raise ValueError("high-spade reductions do not match E01 marginal counts")
    first_trick = histogram[:, 0].sum(axis=(1, 2))
    path = directory / "passing_hand_risk.npz"
    np.savez_compressed(path, general=general, clubs=clubs, high_spades=high_spades, first_trick=first_trick)
    _write_table(directory / "passing_hand_risk.csv", general, clubs, high_spades)
    metadata = {"deals": manifest["deals"], "plays": manifest["plays"], "min_samples": MIN_SAMPLES,
                "general": ["card", "suit_count", "lower_count"],
                "clubs": ["card", "suit_count", "lower_count", "has_c2"],
                "high_spades": ["card", "suit_count", "low_spades", "has_sq", "nonspade_voids"],
                "fallback": "specialized -> general -> suit count -> card marginal"}
    (directory / "passing_hand_risk.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Reduced {manifest['plays']:,} E01 plays: {path}", flush=True)
    return path


class PassingRiskTable:
    """Use supported detailed conditions, falling back to broader E01 estimates."""

    def __init__(self, path: Path, min_samples: int = MIN_SAMPLES) -> None:
        if min_samples <= 0:
            raise ValueError("minimum sample count must be positive")
        with np.load(path, allow_pickle=False) as archive:
            general, clubs, high_spades = (archive[name] for name in ("general", "clubs", "high_spades"))
            first_trick = archive["first_trick"]
        self.min_samples = min_samples
        marginal = general.sum(axis=(1, 2))
        _, self.marginal_h, self.marginal_q = _risk(marginal)
        self.marginal_penalty = self.marginal_h + 13 * self.marginal_q
        winners = marginal[:, 1:].sum(axis=-1)
        self.point_given_win = np.divide(winners - marginal[:, 1], winners, where=winners > 0,
                                         out=np.zeros(52, dtype=float))
        first_n, first_h, first_q = _risk(first_trick)
        self.first_penalty = np.where(first_n > 0, first_h + 13 * first_q, self.marginal_penalty)

        suit_n, suit_h, suit_q = _risk(general.sum(axis=2))
        suit_h = np.where(suit_n >= min_samples, suit_h, self.marginal_h[:, None])
        suit_q = np.where(suit_n >= min_samples, suit_q, self.marginal_q[:, None])
        n, h, q = _risk(general)
        self.general_h = np.where(n >= min_samples, h, suit_h[:, :, None])
        self.general_q = np.where(n >= min_samples, q, suit_q[:, :, None])
        self.clubs = _risk(clubs)
        self.high_spades = _risk(high_spades)

    def estimate(self, hands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the two per-card risk components for a batch of 13-card hands."""
        if hands.ndim != 2 or hands.shape[1] != 13:
            raise ValueError("expected a batch of 13-card hands")
        rows = np.arange(len(hands))[:, None]
        masks = np.zeros((len(hands), 52), dtype=bool)
        masks[rows, hands] = True
        grouped = masks.reshape(len(hands), 4, 13)
        lengths = grouped.sum(axis=-1)
        lower_counts = np.cumsum(grouped, axis=-1) - grouped
        suits, ranks = hands // 13, hands % 13
        k = lengths[rows, suits]
        lower = lower_counts[rows, suits, ranks]
        hearts = self.general_h[hands, k, lower].copy()
        pigs = self.general_q[hands, k, lower].copy()

        mask = suits == 0
        row_indices, _ = np.nonzero(mask)
        args = (hands[mask], k[mask], lower[mask], masks[row_indices, 0].astype(np.int64))
        n, h, q = (table[args] for table in self.clubs)
        hearts[mask] = np.where(n >= self.min_samples, h, hearts[mask])
        pigs[mask] = np.where(n >= self.min_samples, q, pigs[mask])

        mask = hands >= QUEEN_INDEX
        row_indices, _ = np.nonzero(mask)
        low_spades = grouped[:, 3, :10].sum(axis=-1)
        voids = (lengths[:, :3] == 0).sum(axis=-1)
        args = (hands[mask] - QUEEN_INDEX, k[mask], low_spades[row_indices],
                masks[row_indices, QUEEN_INDEX].astype(np.int64), voids[row_indices])
        n, h, q = (table[args] for table in self.high_spades)
        hearts[mask] = np.where(n >= self.min_samples, h, hearts[mask])
        pigs[mask] = np.where(n >= self.min_samples, q, pigs[mask])
        return hearts, pigs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    build(parser.parse_args().experiment)
