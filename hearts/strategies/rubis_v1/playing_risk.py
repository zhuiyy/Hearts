"""Fixed V1 remaining-hand risk tables, built once from E01 trajectories."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .passing_risk import MIN_SAMPLES, QUEEN_INDEX


DEFAULT_DIRECTORY = Path(__file__).parent / "results/e01_seed42/summary_001000000"
TABLE_NAME = "playing_hand_risk.npz"
CORE = ("b", "n", "l_self", "h_ext")
FEATURE_SIZES = {
    "b": 52, "n": 12, "l_self": 13, "h_ext": 13, "h_left": 14,
    "v_ext": 4, "k_self": 12, "v_self": 4, "q_owner": 4, "q_void": 2,
}
LEVELS = {
    "hearts": (("b",), ("b", "n"), CORE, CORE + ("h_left", "v_ext"),
               CORE + ("h_left", "v_ext", "k_self", "v_self")),
    "pig": (("b",), ("b", "n"), CORE, CORE + ("q_owner", "q_void"),
            CORE + ("q_owner", "q_void", "k_self", "v_self", "v_ext")),
}


def remaining_features(owners: np.ndarray, seats: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    """Encode every remaining own card. Owners are absolute seats or -1 (played).

    Both offline rows and online hypothetical deals use this same encoder.
    The hand-size and suit-length keys are stored zero-based.
    """
    own = owners == seats[:, None]
    outside = (owners >= 0) & ~own
    rows, cards = np.nonzero(own)
    suits, ranks = cards // 13, cards % 13
    own_suits = own.reshape(-1, 4, 13)
    ext_suits = outside.reshape(-1, 4, 13)
    lengths = own_suits.sum(axis=-1, dtype=np.int16)
    own_lower = np.cumsum(own_suits, axis=-1, dtype=np.int16) - own_suits
    ext_higher = np.cumsum(ext_suits[:, :, ::-1], axis=-1, dtype=np.int16)[:, :, ::-1] - ext_suits
    owners_by_suit = owners.reshape(-1, 4, 13)
    voids = np.zeros(lengths.shape, dtype=np.int8)
    for seat in range(4):
        voids += ((owners_by_suit == seat).sum(axis=-1) == 0) & (seats != seat)[:, None]
    queen_owner = owners[:, QUEEN_INDEX]
    queen_void = ~(owners_by_suit == queen_owner[:, None, None]).any(axis=-1)
    heart_count = (owners[:, 26:39] >= 0).sum(axis=-1)
    outside_hearts = outside[:, 26:39].any(axis=-1)
    eligible_h = (suits == 2) | outside_hearts[rows]
    eligible_q = (queen_owner[rows] >= 0) & ((queen_owner[rows] != seats[rows]) | (cards == QUEEN_INDEX))
    features = {
        "b": cards,
        "n": lengths.sum(axis=-1)[rows] - 1,
        "l_self": own_lower[rows, suits, ranks],
        "h_ext": ext_higher[rows, suits, ranks],
        "h_left": heart_count[rows],
        "v_ext": voids[rows, suits],
        "k_self": lengths[rows, suits] - 1,
        "v_self": (lengths == 0).sum(axis=-1)[rows],
        "q_owner": (queen_owner[rows] - seats[rows]) % 4,
        "q_void": queen_void[rows, suits] & (queen_owner[rows] != seats[rows]),
    }
    return rows, features, eligible_h, eligible_q


def encode(features: dict, names: tuple[str, ...]) -> np.ndarray:
    keys = np.zeros(len(features["b"]), dtype=np.int64)
    for name in names:
        keys = keys * FEATURE_SIZES[name] + features[name]
    return keys


def key_count(names: tuple[str, ...]) -> int:
    return int(np.prod([FEATURE_SIZES[name] for name in names], dtype=np.int64))


def trajectory_observations(records: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct full post-action ownership and labels for each retained card."""
    if len(records) % 52:
        raise ValueError("E01 chunks must contain complete deals")
    deals = len(records) // 52
    cards = records["card"].reshape(deals, 52)
    seats = records["X"][np.arange(len(records)), records["card"]].reshape(deals, 52) - 1
    if np.any((seats < 0) | (seats > 3)) or np.any(np.sort(cards, axis=1) != np.arange(52)):
        raise ValueError("invalid E01 action ownership")
    deal_indices = np.arange(deals)[:, None]
    owners = np.empty((deals, 52), dtype=np.int8)
    ordinal = np.empty_like(owners)
    owners[deal_indices, cards] = seats
    ordinal[deal_indices, cards] = np.arange(52)
    all_remaining = np.where(ordinal[:, None, :] > np.arange(52)[None, :, None],
                             owners[:, None, :], -1).reshape(-1, 52)
    rows, features, eligible_h, eligible_q = remaining_features(all_remaining, seats.ravel())
    future_hearts = np.empty_like(owners)
    future_pig = np.empty_like(owners)
    future_hearts[deal_indices, cards] = (records["won"] * records["hearts"]).reshape(deals, 52)
    future_pig[deal_indices, cards] = (records["won"] * records["pig"]).reshape(deals, 52)
    hearts = future_hearts[rows // 52, features["b"]]
    pigs = future_pig[rows // 52, features["b"]]
    if len(rows) != deals * 312 or np.any(hearts[~eligible_h]) or np.any(pigs[~eligible_q]):
        raise ValueError("trajectory labels contradict remaining-card rules")
    return features, eligible_h, eligible_q, hearts, pigs


def _rollup(keys: np.ndarray, counts: np.ndarray, totals: np.ndarray, divisor: int) -> tuple:
    parent = keys // divisor
    starts = np.flatnonzero(np.r_[True, parent[1:] != parent[:-1]])
    return parent[starts], np.add.reduceat(counts, starts), np.add.reduceat(totals, starts)


def build(experiment: Path) -> Path:
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    directory = experiment / f"summary_{manifest['deals']:09d}"
    directory.mkdir(exist_ok=True)
    # Dense counters allow streaming aggregation without retaining expanded rows.
    # Only observed keys are serialized, and all coarse levels derive from L4.
    counters = {metric: np.zeros(key_count(levels[-1]), dtype=np.uint32) for metric, levels in LEVELS.items()}
    totals = {metric: np.zeros_like(counts) for metric, counts in counters.items()}
    observed = dict.fromkeys(LEVELS, 0)
    observations = 0
    began = perf_counter()
    for index, chunk in enumerate(manifest["chunks"], 1):
        with np.load(experiment / chunk["path"], allow_pickle=False) as archive:
            features, eligible_h, eligible_q, hearts, pigs = trajectory_observations(archive["records"])
        observations += len(hearts)
        for metric, eligible, labels in (("hearts", eligible_h, hearts), ("pig", eligible_q, pigs)):
            keys = encode(features, LEVELS[metric][-1])[eligible]
            np.add.at(counters[metric], keys, 1)
            np.add.at(totals[metric], keys, labels[eligible])
            observed[metric] += len(keys)
        if index % 50 == 0 or index == len(manifest["chunks"]):
            print(f"{index}/{len(manifest['chunks'])} chunks, {observations:,} observations, "
                  f"{perf_counter() - began:.1f}s", flush=True)
    if observations != manifest["deals"] * 312:
        raise ValueError("incorrect total remaining-card observations")

    output = {}
    summary = {}
    for metric, levels in LEVELS.items():
        dense_counts = counters.pop(metric)
        dense_totals = totals.pop(metric)
        keys = np.flatnonzero(dense_counts)
        counts, sums = dense_counts[keys], dense_totals[keys]
        del dense_counts, dense_totals
        if int(counts.sum(dtype=np.uint64)) != observed[metric]:
            raise ValueError("aggregation lost observations")
        summary[metric] = {}
        for level in reversed(range(len(levels))):
            name = f"{metric}_{level}"
            output[name + "_keys"] = keys
            output[name + "_counts"] = counts
            output[name + "_totals"] = sums
            summary[metric][str(level)] = {
                "observed_keys": len(keys),
                "supported_keys": int((counts >= MIN_SAMPLES).sum()),
                "observations": int(counts.sum(dtype=np.uint64)),
                "label_sum": int(sums.sum(dtype=np.uint64)),
            }
            if level:
                divisor = key_count(levels[level][len(levels[level - 1]):])
                keys, counts, sums = _rollup(keys, counts, sums, divisor)
    # An action in trick t supplied the same future label at exactly t-1
    # previous own post-action states. Verify totals against the E01 report.
    with np.load(directory / "conditional_histograms.npz", allow_pickle=False) as archive:
        joint = archive["counts"].sum(axis=(0, 2, 3))[:, 1:].reshape(13, 5, 2)
    weighted = joint * np.arange(13)[:, None, None]
    expected_hearts = int((weighted * np.arange(5)[None, :, None]).sum())
    expected_pig = int(weighted[:, :, 1].sum())
    if (summary["hearts"]["0"]["label_sum"] != expected_hearts
            or summary["pig"]["0"]["label_sum"] != expected_pig):
        raise ValueError("remaining-card labels disagree with E01 trick outcomes")
    path = directory / TABLE_NAME
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **output)
    temporary.replace(path)
    metadata = {"deals": manifest["deals"], "observations": observations, "eligible": observed,
                "min_samples": MIN_SAMPLES, "levels": LEVELS, "counts": summary}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {path} ({perf_counter() - began:.1f}s)", flush=True)
    return path


class PlayingRiskTable:
    """Fixed hierarchy with a direct marginal fallback for each card."""

    def __init__(self, path: Path, min_samples: int = MIN_SAMPLES) -> None:
        if min_samples <= 0:
            raise ValueError("minimum sample count must be positive")
        self.min_samples = min_samples
        self.tables = {}
        with np.load(path, allow_pickle=False) as archive:
            for metric, levels in LEVELS.items():
                self.tables[metric] = []
                for level in range(len(levels)):
                    name = f"{metric}_{level}"
                    keys = archive[name + "_keys"]
                    counts = archive[name + "_counts"]
                    means = archive[name + "_totals"] / counts
                    self.tables[metric].append((keys, counts, means))

    def _estimate(self, metric: str, features: dict, eligible: np.ndarray) -> np.ndarray:
        result = np.zeros(len(eligible))
        pending = np.flatnonzero(eligible)
        for level in reversed(range(len(LEVELS[metric]))):
            if not len(pending):
                break
            keys, counts, means = self.tables[metric][level]
            if not len(keys):
                continue
            names = LEVELS[metric][level]
            query = encode({name: features[name][pending] for name in names}, names)
            locations = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
            supported = (keys[locations] == query) & (counts[locations] >= (self.min_samples if level else 1))
            result[pending[supported]] = means[locations[supported]]
            pending = pending[~supported]
        if len(pending):
            raise ValueError(f"missing eligible {metric} marginal for cards {features['b'][pending]}")
        return result

    def estimate(self, owners: np.ndarray, seat: int) -> tuple[np.ndarray, np.ndarray]:
        """Return summed heart and pig risk for every sampled remaining hand."""
        rows, features, eligible_h, eligible_q = remaining_features(owners, np.full(len(owners), seat))
        hearts = self._estimate("hearts", features, eligible_h)
        pigs = self._estimate("pig", features, eligible_q)
        return (np.bincount(rows, weights=hearts, minlength=len(owners)),
                np.bincount(rows, weights=pigs, minlength=len(owners)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    build(parser.parse_args().experiment)
