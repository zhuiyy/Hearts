"""Paired pass/play substitutions in one seat against three unchanged win7 agents."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from hearts.core.deal import Deal
from hearts.core.passing import Pass
from hearts.core.player import Player, PlayerState
from hearts.strategies.rubis_v1.API import RubisV1
from hearts.strategies.rubis_v1.memory import CARDS
from hearts.strategies.win7.API import Win7Strategy
from .collect import PARAMETERS, ROOT, record, stream_seed
from .analysis import RULES, DIRECTIONS, estimate, features, read_block, replay

CELLS = ("WW", "RW", "WR", "RR")
FIELDS = ("score", "hearts", "queen", "moon", "q_discard", "q_over", "q_self", "void_any")


def alternative(row, seat, cell, play_seed):
    agents = [Win7Strategy() for _ in range(4)]
    if cell[1] == "R":
        agents[seat] = RubisV1(seed=play_seed, **PARAMETERS)
    players = tuple(Player(PlayerState(i), agent) for i, agent in enumerate(agents))
    deal = Deal(players, RULES, row["seed"], row["number"])
    deal.deal_cards()
    passes = [tuple(CARDS[c] for c in p) for p in row["passes"]]
    if cell[0] == "W":
        passes[seat] = Win7Strategy().choose_pass(deal.get_observation(seat))
    Pass.execute(deal.state, RULES, passes)
    deal.run()
    return json.loads(json.dumps(record(deal.history)))


def collect(task):
    root, block, cfg = task
    data = read_block(root, block)
    cases = []
    for match in data["matches"]:
        if match["layout"] != "RWWW":
            continue
        seat = match["rotation"]
        for row in match["deals"][:cfg["fixed"]]:
            if not row["passes"]:
                continue
            seed = stream_seed(cfg["seed"], block, row["number"], seat, "play", seat)
            cells = {c: alternative(row, seat, c, seed) for c in CELLS[:-1]}
            cells["RR"] = row
            if cells["WW"]["passes"] == row["passes"] and (
                    cells["WR"] != row or cells["RW"] != cells["WW"]):
                raise ValueError("identical passes changed continuation")
            cases.append(dict(seat=seat, **cells))
    path = root / "cross" / f"block_{block:04d}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(cases, separators=(",", ":")).encode(), mtime=0))
    return block


def analyze(root, cfg):
    rows = []
    identical = 0
    for block in range(1, cfg["blocks"]+1):
        cases = read_block(root / "cross", block)
        reference = {(m["rotation"], d["number"]): d for m in read_block(root, block)["matches"]
                     if m["layout"] == "RWWW" for d in m["deals"][:cfg["fixed"]] if d["passes"]}
        for case in cases:
            seat = case["seat"]
            rr = case["RR"]
            if reference.pop((seat, rr["number"])) != rr:
                raise ValueError("unmatched comparison")
            identical += int(case["WW"]["passes"] == rr["passes"])
            for cell in CELLS:
                d = case[cell]
                if cell != "RR":
                    replay(d)
                if d["seed"] != rr["seed"] or d["passes"] != case[cell[0]+"W"]["passes"]:
                    raise ValueError("inconsistent cards")
                s = features(d)[seat]
                rows.append([block, rr["number"], seat, cell, *[s[k] for k in FIELDS]])
        if reference:
            raise ValueError("missing comparison")
    with (root / "cross.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["block", "number", "seat", "pass_play", *FIELDS])
        writer.writerows(sorted(rows))
    # All four focal seats have the same underlying deal.
    keys = sorted({(r[0], r[1]) for r in rows})
    strata = [(number-1) % len(DIRECTIONS) for _, number in keys]
    values = {c: np.array([r[4:] for r in sorted(rows) if r[3] == c]).reshape(
        len(keys), 4, len(FIELDS)).mean(axis=1) for c in CELLS}
    result = dict(identical=identical, n=len(keys), cells={
        c: dict(zip(FIELDS, x.mean(axis=0).tolist())) for c, x in values.items()})
    for a, b in (("RR", "WW"), ("RR", "WR"), ("RW", "WW"), ("RR", "RW"), ("WR", "WW")):
        result[a+"-"+b] = {k: estimate(col, strata)
                            for k, col in zip(FIELDS, (values[a]-values[b]).T)}
    (root / "cross.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
    (args.output / "cross").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i in pool.map(collect, [(args.output, i, config) for i in range(1, config["blocks"]+1)]):
            print("cross", i, flush=True)
    print(analyze(args.output, config)["cells"])


if __name__ == "__main__":
    main()
