"""Query the empirical E01 estimates by card and exact or partial CardLocation."""

import argparse
import json
from pathlib import Path

import numpy as np

from hearts.evaluation.display import format_card

from .e01 import PRIOR_NAMES
from .e01_report import metrics, outcome_bins
from .memory import CARDS


CARD_CODES = {format_card(card): index for index, card in enumerate(CARDS)}


def query(
    experiment: Path, card: str,
    locations: dict[str, int] | None = None,
    exact_state: tuple[int, ...] | None = None,
    trick: int | None = None,
    win_prior: str | None = None,
    pig_prior: str | None = None,
) -> dict:
    card_index = CARD_CODES[card.upper()]
    conditions = {CARD_CODES[code.upper()]: value for code, value in (locations or {}).items()}
    if exact_state is not None and (len(exact_state) != 52 or any(not -4 <= value <= 4 for value in exact_state)):
        raise ValueError("exact state requires 52 integers from -4 to 4")
    if any(not -4 <= value <= 4 for value in conditions.values()):
        raise ValueError("CardLocation conditions must be from -4 to 4")
    if trick is not None and not 1 <= trick <= 13:
        raise ValueError("trick must be from 1 to 13")
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    histogram = np.zeros(11, dtype=np.int64)
    for chunk in manifest["chunks"]:
        with np.load(experiment / chunk["path"], allow_pickle=False) as archive:
            rows = archive["records"]
        selected = rows["card"] == card_index
        if trick is not None:
            selected &= rows["trick"] == trick
        if win_prior is not None:
            selected &= rows["win_prior"] == PRIOR_NAMES.index(win_prior)
        if pig_prior is not None:
            selected &= rows["pig_prior"] == PRIOR_NAMES.index(pig_prior)
        matches = rows[selected]
        for index, value in conditions.items():
            matches = matches[matches["X"][:, index] == value]
        if exact_state is not None:
            matches = matches[np.all(matches["X"] == exact_state, axis=1)]
        histogram += np.bincount(outcome_bins(matches), minlength=11)
    return metrics(histogram)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--card", required=True, choices=tuple(CARD_CODES))
    parser.add_argument("--known", action="append", default=[], metavar="CARD=VALUE",
                        help="Filter a CardLocation coordinate, e.g. SQ=-3")
    parser.add_argument("--state", help="Comma-separated array of all 52 CardLocation values")
    parser.add_argument("--trick", type=int)
    parser.add_argument("--win-prior", choices=PRIOR_NAMES)
    parser.add_argument("--pig-prior", choices=PRIOR_NAMES)
    args = parser.parse_args()
    conditions = {}
    for condition in args.known:
        card, value = condition.split("=", 1)
        conditions[card] = int(value)
    state = tuple(map(int, args.state.split(","))) if args.state else None
    result = query(args.experiment, args.card, conditions, state, args.trick, args.win_prior, args.pig_prior)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
