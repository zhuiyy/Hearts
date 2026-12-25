"""Paired, independent held-out deals against three V1 opponents."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from hearts.core.card import QUEEN_OF_SPADES, Suit
from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from ..rubis_v1.API import RubisV1
from ..rubis_v1.e01 import seeds_for_deal
from .API import DEFAULT_DIRECTORY, RubisV15
from .passing import FastPassing


def paired(number, seed, directory, rollouts):
    # A new deck per pair. Rotate the focal seat independently of pass direction.
    focal = ((number-1) // 4) % 4
    deck, seeds = seeds_for_deal(seed, number)
    row = dict(number=number, focal=focal, deck=deck)
    for name in ("v1", "v15"):
        players = []
        for seat, stream in enumerate(seeds):
            if seat == focal and name == "v15":
                agent = RubisV15(seed=stream, risk_directory=directory, rollouts=rollouts)
            else:
                agent = RubisV1(seed=stream)
                agent.passing = FastPassing(agent.passing.risk)
            players.append(Player(PlayerState(seat), agent))
        deal = Deal(players, RuleSet.standard(), deck, number)
        result = deal.run()
        captured = [play.card for trick in deal.history.public.tricks if trick.winner == focal
                    for play in trick.plays]
        hearts = sum(c.suit == Suit.HEARTS for c in captured)
        pig = int(QUEEN_OF_SPADES in captured)
        row[name] = dict(score=result.score_deltas[focal], raw=hearts + 13*pig, hearts=hearts,
                         pig=pig, moon_shooter=result.moon_shooter)
    return row


def comparison(rows, metric):
    a = [r["v1"][metric] for r in rows]
    b = [r["v15"][metric] for r in rows]
    delta = [y-x for x, y in zip(a, b)]
    diff = mean(delta)
    radius = 1.96 * stdev(delta) / len(delta)**0.5
    return dict(v1=mean(a), v15=mean(b), difference=diff, paired_normal_ci95=[diff-radius, diff+radius])


def run(deals, workers, seed, directory, rollouts, output):
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    if deals < 16 or deals % 16 or seed == provenance["seed"]:
        raise ValueError("use a held-out seed and positive multiples of 16 deals")
    start = perf_counter()
    job = partial(paired, seed=seed, directory=directory, rollouts=rollouts)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(job, range(1, deals+1)):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(f"{len(rows)}/{deals} pairs, {perf_counter()-start:.1f}s", flush=True)
    metrics = {k: comparison(rows, k) for k in ("raw", "hearts", "pig", "score")}
    report = dict(seed=seed, pairs=deals, rollouts=rollouts, tables=provenance["sha256"],
                  seconds=perf_counter()-start, metrics=metrics, pairs_data=rows)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deals", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=15001)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument("--rollouts", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.deals, args.workers, args.seed, args.directory, args.rollouts, args.output)
