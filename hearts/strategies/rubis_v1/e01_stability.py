"""Compare E01 estimates from two disjoint, equal-sized sets of independent Deals."""

import argparse
import csv
import json
from math import sqrt
from pathlib import Path

import numpy as np

from hearts.evaluation.display import format_card

from .e01_report import aggregate
from .memory import CARDS


METRIC_VALUES = {
    "p_win": np.array([0] + [1] * 10),
    "mean_hearts_given_win": np.repeat(np.arange(5), 2),
    "p_pig_given_win": np.tile([0, 1], 5),
    "p_safe_given_win": np.array([1] + [0] * 9),
    "expected_penalty": np.array([0] + [hearts + 13 * pig for hearts in range(5) for pig in range(2)]),
}


def estimate(histogram: np.ndarray, metric: str) -> tuple[int, float | None, float | None]:
    values = METRIC_VALUES[metric]
    counts = histogram if len(values) == 11 else histogram[1:]
    total = int(counts.sum())
    if not total:
        return 0, None, None
    summed = float(np.dot(counts, values))
    mean = summed / total
    error = None
    if total > 1:
        summed_squares = float(np.dot(counts, values * values))
        variance = max(0, (summed_squares - summed * mean) / (total - 1))
        error = sqrt(variance / total)
    return total, mean, error


def compare(first: np.ndarray, second: np.ndarray, minimum: int) -> list[dict]:
    results = []
    for metric in METRIC_VALUES:
        differences = []
        z_scores = []
        for a, b in zip(first.reshape(-1, 11), second.reshape(-1, 11), strict=True):
            n_a, x_a, se_a = estimate(a, metric)
            n_b, x_b, se_b = estimate(b, metric)
            if min(n_a, n_b) < minimum:
                continue
            difference = abs(x_a - x_b)
            differences.append(difference)
            error = sqrt(se_a * se_a + se_b * se_b)
            if error > 0:
                z_scores.append(difference / error)
        if differences:
            results.append({
                "metric": metric,
                "minimum_samples_per_half": minimum,
                "compared_groups": len(differences),
                "mean_absolute_difference": float(np.mean(differences)),
                "median_absolute_difference": float(np.median(differences)),
                "max_absolute_difference": max(differences),
                "groups_with_nonzero_standard_error": len(z_scores),
                "fraction_within_1_96_standard_errors": (
                    sum(score <= 1.96 for score in z_scores) / len(z_scores) if z_scores else None
                ),
            })
    return results


def analyze(experiment: Path) -> Path:
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    deals = manifest["deals"]
    half = deals // 2
    first_chunks = [chunk for chunk in manifest["chunks"] if chunk["start"] <= half]
    second_chunks = [chunk for chunk in manifest["chunks"] if chunk["start"] > half]
    if sum(chunk["deals"] for chunk in first_chunks) != half or sum(chunk["deals"] for chunk in second_chunks) != half:
        raise ValueError("the two half-samples must align with complete data chunks")
    first = aggregate(experiment, {"chunks": first_chunks})
    second = aggregate(experiment, {"chunks": second_chunks})
    first_card, second_card = first.sum(axis=(1, 2, 3)), second.sum(axis=(1, 2, 3))
    views = (
        ("card", first_card, second_card),
        ("card_trick", first.sum(axis=(2, 3)), second.sum(axis=(2, 3))),
        ("card_trick_priors", first, second),
    )
    comparisons = [{"view": view, **row} for view, a, b in views for row in compare(a, b, 1000)]
    directory = experiment / f"summary_{deals:09d}"
    path = directory / "split_stability.json"
    result = {"deals_per_half": half, "first_deals": [1, half], "second_deals": [half + 1, deals],
              "comparisons": comparisons}
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (directory / "split_stability.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    with (directory / "split_stability_by_card.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("card", "metric", "first_samples", "second_samples", "first_estimate", "second_estimate", "difference"))
        for card, a, b in zip(CARDS, first_card, second_card, strict=True):
            for metric in METRIC_VALUES:
                n_a, x_a, _ = estimate(a, metric)
                n_b, x_b, _ = estimate(b, metric)
                writer.writerow((format_card(card), metric, n_a, n_b, x_a, x_b,
                                 abs(x_a - x_b) if x_a is not None and x_b is not None else None))
    print(json.dumps(result, indent=2), flush=True)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    analyze(parser.parse_args().experiment)
