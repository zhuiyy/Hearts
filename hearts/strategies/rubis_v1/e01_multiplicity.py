"""Count exact CardLocation vectors and exact (CardLocation, action) pairs in E01."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np


def pack_records(locations: np.ndarray, cards: np.ndarray) -> np.ndarray:
    """Encode 52 signed values in 26 exact bytes and append the card index."""
    if locations.ndim != 2 or locations.shape[1] != 52 or len(locations) != len(cards):
        raise ValueError("expected one 52-dimensional location vector per card")
    if np.any(locations < -4) or np.any(locations > 4):
        raise ValueError("invalid location value")
    shifted = (locations + 4).astype(np.uint8)
    result = np.empty((len(cards), 27), dtype=np.uint8)
    result[:, :26] = (shifted[:, ::2] << 4) | shifted[:, 1::2]
    result[:, 26] = cards
    return result


def multiplicity_counts(packed: np.ndarray) -> tuple[Counter, Counter]:
    """Return multiplicity histograms for exact X and exact (X, C)."""
    if packed.ndim != 2 or packed.shape[1] != 27 or not len(packed):
        raise ValueError("expected nonempty packed records")
    ordered = np.sort(np.ascontiguousarray(packed).view("V27").ravel()).view(np.uint8).reshape(-1, 27)
    location_changed = np.any(ordered[:-1, :26] != ordered[1:, :26], axis=1)
    action_changed = location_changed | (ordered[:-1, 26] != ordered[1:, 26])
    histograms = []
    for changed in (location_changed, action_changed):
        boundaries = np.concatenate(([0], np.flatnonzero(changed) + 1, [len(ordered)]))
        sizes, counts = np.unique(np.diff(boundaries), return_counts=True)
        histograms.append(Counter(dict(zip(map(int, sizes), map(int, counts), strict=True))))
    return histograms[0], histograms[1]


def describe(histogram: Counter) -> dict:
    groups = sum(histogram.values())
    samples = sum(size * count for size, count in histogram.items())
    return {
        "samples": samples,
        "distinct": groups,
        "mean_samples_per_distinct": samples / groups,
        "maximum_samples_per_distinct": max(histogram),
        "singletons": histogram[1],
        "singleton_group_share": histogram[1] / groups,
        "singleton_sample_share": histogram[1] / samples,
        "repeated_groups": groups - histogram[1],
        "samples_in_repeated_groups": samples - histogram[1],
    }


def analyze(experiment: Path) -> Path:
    started = perf_counter()
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    deals = manifest["deals"]
    # Vectors from distinct play ordinals cannot be equal because their numbers of
    # negative entries differ. Grouping by ordinal bounds each sort to N deals.
    packed = np.empty((52, deals, 27), dtype=np.uint8)
    offset = 0
    for chunk in manifest["chunks"]:
        with np.load(experiment / chunk["path"], allow_pickle=False) as archive:
            rows = archive["records"]
        count = chunk["deals"]
        if chunk["start"] != offset + 1 or len(rows) != count * 52:
            raise RuntimeError("data chunks must contain contiguous complete deals")
        exact = pack_records(rows["X"], rows["card"]).reshape(count, 52, 27)
        if not np.all((rows["X"] < 0).sum(axis=1).reshape(count, 52) == np.arange(52)):
            raise RuntimeError("card-location state did not match the play ordinal")
        packed[:, offset:offset + count, :] = exact.transpose(1, 0, 2)
        offset += count
    if offset != deals:
        raise RuntimeError("manifest and data count do not match")

    location_hist, action_hist = Counter(), Counter()
    by_ordinal = []
    for ordinal, group in enumerate(packed, 1):
        x, cx = multiplicity_counts(group)
        location_hist.update(x)
        action_hist.update(cx)
        by_ordinal.append({"ordinal": ordinal, **{f"x_{k}": v for k, v in describe(x).items()},
                           **{f"cx_{k}": v for k, v in describe(cx).items()}})
        if ordinal % 13 == 0:
            print(f"Analyzed {ordinal}/52 play ordinals", flush=True)

    directory = experiment / f"summary_{deals:09d}"
    metadata = {
        "deals": deals, "samples": deals * 52,
        "X": describe(location_hist), "C_X": describe(action_hist),
        "elapsed_seconds": perf_counter() - started,
        "method": "collision-free 4-bit encoding, exact byte sorting, partitioned by number of preceding plays",
    }
    path = directory / "location_multiplicity.json"
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (directory / "location_multiplicity.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("sample_count", "distinct_X", "samples_for_X", "distinct_C_X", "samples_for_C_X"))
        for size in sorted(location_hist.keys() | action_hist.keys()):
            writer.writerow((size, location_hist[size], size * location_hist[size],
                             action_hist[size], size * action_hist[size]))
    with (directory / "location_multiplicity_by_ordinal.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(by_ordinal[0]))
        writer.writeheader()
        writer.writerows(by_ordinal)
    print(json.dumps(metadata, indent=2), flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    analyze(parser.parse_args().experiment)
