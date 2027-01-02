"""Audit paired deals, freeze match standings at 100 and decompose the score gap."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from hearts.core.results import rank_scores
from hearts.strategies.rubis_v1_5 import win7_report
from hearts.evaluation.experiments.archive import matches_snapshot
from hearts.evaluation.experiments.e05.analysis import (
    estimate, replay, validate_match,
)
from .. import analysis, tournament as panel
from . import unanimous as run


def read_game(root, opp, b, layout, rot, policy):
    order = panel.e05.seats(layout, rot)
    totals = [0] * 4
    rows, length = [], None
    while length is None or len(rows) < panel.FIXED:
        n = len(rows) + 1
        row = panel.read(panel.path_for(root / policy, opp, b, n, layout, rot))
        replay(row)
        rows.append(row)
        if length is None:
            totals = [a + d for a, d in zip(totals, row["scores"], strict=True)]
            if max(totals) >= 100:
                length = n
        for index, seat, old, new in row["changes"]:
            i, j = divmod(index, 4)
            tr = row["tricks"][i]
            hand = [t[1 + (seat - t[0]) % 4] for t in row["tricks"][i:]]
            hearts = sorted(c for c in hand if 26 <= c <= 38)
            if (order[seat] != "R" or not j or (tr[0] + j) % 4 != seat or tr[j+1] != new
                    or tr[1] // 13 == 2 or old != hearts[-1] or len(hand) < 2
                    or (len(hearts) > 1 and new != hearts[-2])
                    or (len(hearts) == 1 and (new in hearts or policy == "old"))):
                raise ValueError("invalid discard override")
    ranks = list(rank_scores(tuple(totals)))
    winners = [i for i, r in enumerate(ranks) if r == 1]
    validate_match(dict(scores=totals, ranks=ranks, winners=winners, deals=rows, length=length),
                   [panel.deck_seed(b, i+1) for i in range(len(rows))], panel.FIXED)
    game = analysis.sides([[int(r == 1), r, s] for r, s in zip(ranks, totals)], order)
    return rows, game, [opp, policy, b, layout, rot, order, length, *totals, *ranks]


def shooter(row, order):
    return "-" if row["moon"] is None else order[row["moon"]]


def first_change(old, new, order):
    a, b = ([c for t in row["tricks"] for c in t[1:5]] for row in (old, new))
    if a == b:
        return ["same", "", "", "", ""]
    k = next(i for i in range(52) if a[i] != b[i])
    seat = (old["tricks"][k // 4][0] + k % 4) % 4
    if order[seat] != "R" or not any(x[0] == k for x in old["changes"] + new["changes"]):
        raise ValueError("unexplained divergence")
    q = a.index(49)
    stage = "before" if q > k else "during" if q // 4 == k // 4 else "after"
    return [stage, k // 4 + 1, seat, a[k], b[k]]


def compare(root, opp, deals, games):
    layouts = panel.e05.LAYOUTS
    hands = np.empty((2, 4, 4, panel.FIXED, 4, 2, len(analysis.HAND)))
    standings = np.empty((2, 4, 4, 4, 2, len(analysis.GAME)))
    counts = Counter()
    groups = defaultdict(lambda: np.zeros(4))
    baseline = Counter()
    base_groups = defaultdict(float)
    if opp == "win7":
        previous = panel.previous.ROOT
        saved = json.loads((previous / "config.json").read_text(encoding="utf-8"))
        if not matches_snapshot(saved, json.loads(json.dumps(panel.previous.configuration()))):
            raise ValueError("unexpected V1.5 archive")
        base_h, base_g, checked, ties = win7_report.panel(previous, 4, True)
    seeds = set()
    for b in range(1, 5):
        for li, layout in enumerate(layouts):
            for rot in range(4):
                order = panel.e05.seats(layout, rot)
                pair = []
                for j, policy in enumerate(("old", "new")):
                    rows, game, line = read_game(root, opp, b, layout, rot, policy)
                    games.append(line)
                    pair.append(rows)
                    counts[policy + "_replayed"] += len(rows)
                    counts[policy + "_ties"] += int(list(line[-4:]).count(1) > 1)
                    standings[j, li, b-1, rot] = game
                for n, (old, new) in enumerate(zip(*pair), 1):
                    if old["passes"] != new["passes"] or old["seed"] != new["seed"]:
                        raise ValueError("unpaired observations")
                    if n > panel.FIXED:
                        continue
                    seeds.add(new["seed"])
                    metrics = hands[:, li, b-1, n-1, rot]
                    for j, row in enumerate((old, new)):
                        metrics[j] = analysis.metrics(row, order)
                        counts[("old" if j == 0 else "new") + "_changes"] += len(row["changes"])
                    transition = shooter(old, order) + ">" + shooter(new, order)
                    if opp == "win7":
                        ref = panel.previous_rows(b, layout, rot)[n-1]
                        if (ref["seed"], ref["passes"]) != (new["seed"], new["passes"]):
                            raise ValueError("unpaired V1.5 archive")
                        tag = shooter(ref, order) + ">" + shooter(new, order)
                        baseline[tag] += 1
                        shift = metrics[1] - analysis.metrics(ref, order)
                        base_groups[tag] += (shift[1, 1] - shift[0, 1]) / 768
                    change = first_change(old, new, order)
                    scores = metrics[:, :, 1]
                    gaps = scores[:, 1] - scores[:, 0]
                    contribution = [1, scores[1, 0] - scores[0, 0], gaps[1] - gaps[0],
                                    metrics[1, 0, 0] - metrics[0, 0, 0]]
                    keys = [transition, change[0]]
                    if change[0] == "before":
                        earlier = old["tricks"][:change[1]-1]
                        points = any(26 <= c <= 38 for t in earlier for c in t[1:5])
                        keys.append("before_scored" if points else "before_zero")
                    for key in keys:
                        groups[key] += contribution
                    deals.append([opp, b, n, layout, rot, order, transition, *change,
                                  *old["scores"], *new["scores"], *scores.flatten(), *gaps])
    if len(seeds) != 48:
        raise ValueError("unexpected independent deal count")
    h = hands.mean(4).reshape(2, 4, -1, 2, len(analysis.HAND))
    g = standings.mean(3)
    summary = {name: analysis.summary(h[i], g[i], None)
               for i, name in enumerate(("old", "new"))}
    delta = (h[1] - h[0]).mean(0)
    strata = np.arange(48) % 4
    summary["paired"] = {
        "gap": estimate(delta[:, 1, 1] - delta[:, 0, 1], strata),
        "own": estimate(delta[:, 0, 1], strata),
        "raw": estimate(delta[:, 0, 0], strata),
    }
    summary["groups"] = {
        k: dict(count=int(v[0]), own=v[1] / 768, gap=v[2] / 768, raw=v[3] / 768)
        for k, v in sorted(groups.items())
    }
    summary["counts"] = dict(counts)
    if opp == "win7":
        base = base_h[:, :, :, :len(analysis.HAND)]
        diff = (h[1] - base).mean(0)
        stats = analysis.summary(base, base_g, None)["balanced"]
        stats["v15"] = stats.pop("v16")
        summary["v15_reference"] = dict(
            replayed=checked, ties=ties, transitions=dict(baseline),
            stats=stats, gap_contributions=dict(base_groups),
            gap_change=estimate(diff[:, 1, 1] - diff[:, 0, 1], strata),
            own_change=estimate(diff[:, 0, 1], strata),
        )
    return summary


def report(root, output):
    saved = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if not matches_snapshot(saved, run.configuration()):
        raise ValueError("panel implementation or settings changed")
    deals, games = [], []
    summary = {opp: compare(root, opp, deals, games) for opp in run.OPPONENTS}
    if len(deals) != 1536 or len(games) != 256:
        raise ValueError("incomplete comparison")
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8",
                                         newline="\n")
    for name, header, rows in (
        ("deals", "opponent block number layout rotation seats moon_old_to_new phase trick seat "
         "old_card new_card old0 old1 old2 old3 new0 new1 new2 new3 old_R old_W new_R new_W "
         "old_gap new_gap", deals),
        ("games", "opponent policy block layout rotation seats length score0 score1 score2 score3 "
         "rank0 rank1 rank2 rank3", games),
    ):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)
    with ZipFile(output / "records.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*.json.gz")):
            archive.writestr(path.relative_to(root).as_posix()[:-3],
                             json.dumps(panel.read(path), indent=2))
        archive.write(root / "config.json", "config.json")
        for name in ("deals.csv", "games.csv", "summary.json"):
            archive.write(output / name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=run.ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.output)
