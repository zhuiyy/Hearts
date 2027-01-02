"""Verify E05 records and summarize seat outcomes with paired, clustered uncertainty."""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import numpy as np
from scipy.stats import t

from hearts.core.deal import Deal
from hearts.core.passing import Pass
from hearts.core.play import Play
from hearts.core.player import Player, PlayerState
from hearts.core.results import rank_scores
from hearts.core.rules import PassDirection, RuleSet
from hearts.strategies.rubis_v1.memory import CARDS
from hearts.strategies.win7.API import Win7Strategy
from .collect import ROOT, LAYOUTS, seats, stream_seed

RULES = RuleSet.standard()
DIRECTIONS = [d.value for d in PassDirection]


def estimate(values, strata=None):
    """Stratified paired mean, Welch-Satterthwaite t interval and two-sided test."""
    x = np.asarray(values, dtype=float)
    labels = np.zeros(len(x)) if strata is None else np.asarray(strata)
    variance = denominator = 0.
    for label in np.unique(labels):
        part = x[labels == label]
        n = len(part)
        if n < 2:
            raise ValueError("each stratum needs at least two independent observations")
        component = n * part.var(ddof=1) / len(x)**2
        variance += component
        denominator += component**2 / (n-1)
    mean = x.mean().item()
    if not variance:
        return dict(n=len(x), mean=mean, ci=None, p=None)
    df = variance**2 / denominator
    radius = float(t.ppf(.975, df) * np.sqrt(variance))
    return dict(n=len(x), mean=mean, ci=[mean-radius, mean+radius],
                p=float(2*t.sf(abs(mean)/np.sqrt(variance), df)))


def holm(results):
    adjusted = 0.
    for i, result in enumerate(sorted(results, key=lambda r: 1 if r["p"] is None else r["p"])):
        if result["p"] is not None:
            adjusted = max(adjusted, min(1., (len(results)-i)*result["p"]))
            result["holm"] = adjusted


def read_block(root, block):
    with gzip.open(root / f"block_{block:04d}.json.gz", "rt", encoding="utf-8") as file:
        return json.load(file)


def validate_match(match, decks, fixed):
    length = match["length"]
    if len(match["deals"]) != max(length, fixed) or length < 1:
        raise ValueError("incorrect panel or game length")
    scores = np.zeros(4, dtype=int)
    for n, deal in enumerate(match["deals"], 1):
        if (n != deal["number"] or deal["seed"] != decks[n-1]
                or deal["direction"] != DIRECTIONS[(n-1) % 4]):
            raise ValueError("unpaired deal")
        if n <= length:
            scores += deal["scores"]
            if (scores.max() >= 100) != (n == length):
                raise ValueError("incorrect stopping time")
    ranks = rank_scores(tuple(scores.tolist()))
    if (scores.tolist() != match["scores"] or list(ranks) != match["ranks"]
            or [i for i, r in enumerate(ranks) if r == 1] != match["winners"]):
        raise ValueError("incorrect game result")


def replay(row):
    """Re-deal, validate passes and all legal actions with Core, and re-score."""
    players = tuple(Player(PlayerState(i), Win7Strategy()) for i in range(4))
    deal = Deal(players, RULES, row["seed"], row["number"])
    deal.deal_cards()
    if row["passes"]:
        Pass.execute(deal.state, RULES, [tuple(CARDS[c] for c in p) for p in row["passes"]])
    deal.start_play()
    for leader, *cards, winner in row["tricks"]:
        trick = deal.state.tricks[-1]
        for pos, card in enumerate(cards):
            Play.execute(deal.state, RULES, (leader+pos) % 4, CARDS[card])
        if trick.winner != winner:
            raise ValueError("wrong winner")
    result = deal.settle()
    if list(result.score_deltas) != row["scores"] or result.moon_shooter != row["moon"]:
        raise ValueError("incorrect deal scores")


def features(row):
    """Recover ownership from the plays. Score components include moon deals."""
    stats = [Counter() for _ in range(4)]
    hands = [set() for _ in range(4)]
    for leader, *cards, winner in row["tricks"]:
        for pos, c in enumerate(cards):
            hands[(leader+pos) % 4].add(c)
        h = sum(26 <= c < 39 for c in cards)
        stats[winner]["hearts"] += h
        if 49 in cards:
            stats[winner]["queen"] = 1
            kind = "discard" if cards[0] < 39 else "self" if cards[(winner-leader)%4] == 49 else "over"
            stats[winner]["q_"+kind] = 1
        stats[winner]["hearts_lead" if winner == leader else "hearts_follow"] += h
    for seat, hand in enumerate(hands):
        s = stats[seat]
        s["score"] = row["scores"][seat]
        s["moon"] = int(row["moon"] == seat)
        s["zero"] = int(s["score"] == 0)
        s["heavy"] = int(s["score"] >= 13)
        s["negative"] = int(s["score"] < 0)
        s["hold_q"] = int(49 in hand)
        s["void"] = 4-len({card//13 for card in hand})
        s["void_any"] = int(s["void"] > 0)
        s["pass_q"] = int(bool(row["passes"]) and 49 in row["passes"][seat])
        if row["passes"]:
            receiver = PassDirection(row["direction"])
            sender = next(i for i in range(4) if receiver.receiver(i) == seat)
            s["receive_q"] = int(49 in row["passes"][sender])
        s["start_q"] = s["hold_q"] + s["pass_q"] - s["receive_q"]
        if s["score"] != s["hearts"] + 13*s["queen"] - 52*s["moon"]:
            raise ValueError("incorrect score decomposition")
    return stats


def averages(values):
    return {key: float(np.mean([row.get(key, 0) for row in values]))
            for key in sorted(set().union(*(row.keys() for row in values)))}


def seat_summary(values):
    scores = np.array([s["score"] for s in values])
    return dict(n=len(values), **averages(values), sd=float(scores.std()),
                hist=dict(sorted(Counter(map(int, scores)).items())))


def paired(rows, fields):
    # Every row contains the two within-rotation seat means for one layout.
    groups = defaultdict(list)
    for key, w, r in rows:
        groups[key].append([w.get(k, 0)-r.get(k, 0) for k in fields])
    if any(len(v) != 4 for v in groups.values()):
        raise ValueError("expected four rotations")
    return {key: np.mean(values, axis=0) for key, values in sorted(groups.items())}


def summarize(root, verify=True):
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    fixed = cfg["fixed"]
    hands, games = defaultdict(list), defaultdict(list)
    by_hand, by_game = defaultdict(list), defaultdict(list)
    details = defaultdict(list)
    checked = 0
    seen = set()
    game_csv = []
    hand_csv = []
    for block in range(1, cfg["blocks"]+1):
        data = read_block(root, block)
        if data["block"] != block or data["game_seed"] != stream_seed(cfg["seed"], block, "deck"):
            raise ValueError("wrong block")
        rng = Random(data["game_seed"])
        decks = [rng.getrandbits(64) for _ in range(max(len(m["deals"]) for m in data["matches"]))]
        if seen.intersection(decks) or len(set(decks)) != len(decks):
            raise ValueError("repeated independent deck seed")
        seen.update(decks)
        if len(data["matches"]) != 16 or {(m["layout"], m["rotation"]) for m in data["matches"]} != {
                (layout, rotation) for layout in LAYOUTS for rotation in range(4)}:
            raise ValueError("incomplete block")
        for m in data["matches"]:
            layout, rotation = m["layout"], m["rotation"]
            order = seats(layout, rotation)
            if order != m["seats"]:
                raise ValueError("wrong rotation")
            validate_match(m, decks, fixed)
            game_rows = []
            for seat, kind in enumerate(order):
                g = dict(score=m["scores"][seat], rank=m["ranks"][seat],
                         win=int(seat in m["winners"]), length=m["length"],
                         shared=int(len(m["winners"]) > 1), threshold=int(m["scores"][seat] >= 100))
                games[layout, kind].append(g)
                game_rows.append(g)
                game_csv.append([block, layout, rotation, seat, kind, *g.values()])
            by_game[layout].append((block, *[averages([game_rows[i] for i in range(4) if order[i] == k])
                                              for k in "WR"]))
            for row in m["deals"]:
                if verify:
                    replay(row)
                checked += 1
                if row["number"] > fixed:
                    continue
                stats = features(row)
                key = (block, row["number"])
                for seat, kind in enumerate(order):
                    s = stats[seat]
                    hands[layout, kind].append(s)
                    hand_csv.append([*key, row["direction"], layout, rotation, seat, kind,
                                     s["score"], s["hearts"], s["queen"], s["moon"], s["void"],
                                     s["start_q"], s["pass_q"], s["receive_q"]])
                    if row["passes"]:
                        if s["start_q"]:
                            details[kind, "original"].append(s)
                        if s["receive_q"]:
                            sender = next(j for j, p in enumerate(row["passes"]) if 49 in p)
                            details[kind, "from_"+order[sender]].append(s)
                        details[kind, "exchange"].append(s)
                by_hand[layout].append((key, *[averages([stats[i] for i in range(4) if order[i] == k])
                                                 for k in "WR"]))
    report = dict(records=checked, unique_decks=len(seen), layouts={}, details={})
    for (kind, group), rows in details.items():
        report["details"][kind+"_"+group] = seat_summary(rows)
    hand_fields = ("score", "hearts", "queen", "moon", "zero", "heavy", "void_any",
                   "q_discard", "q_self", "q_over", "hearts_lead", "hearts_follow")
    game_fields = ("win", "rank", "score", "threshold")
    contrasts = {}
    for layout in LAYOUTS:
        unit = paired(by_hand[layout], hand_fields)
        match = paired(by_game[layout], game_fields)
        strata = np.array([(number-1) % 4 for block, number in unit])
        x = np.array(list(unit.values()))
        y = np.array(list(match.values()))
        contrasts[layout] = (x, y)
        report["layouts"][layout] = dict(
            deal={k: seat_summary(hands[layout, k]) for k in "WR"},
            game={k: averages(games[layout, k]) for k in "WR"},
            hand_diff={field: estimate(col, strata) for field, col in zip(hand_fields, x.T)},
            game_diff={field: estimate(col) for field, col in zip(game_fields, y.T)},
            direction={d: estimate(x[strata == i, 0]) for i, d in enumerate(DIRECTIONS)})
    holm([v["hand_diff"]["score"] for v in report["layouts"].values()] +
         [v["game_diff"]["win"] for v in report["layouts"].values()])
    for name, weights in (("balanced", [.25]*4), ("adjacent_minus_opposite", [0, 1, -1, 0]),
                          ("one_W_minus_one_R", [1, 0, 0, -1])):
        x, y = [sum(w*contrasts[k][i] for w, k in zip(weights, LAYOUTS)) for i in range(2)]
        report[name] = {**{field: estimate(col, strata) for field, col in zip(hand_fields, x.T)},
                        "win": estimate(y[:, 0]), "rank": estimate(y[:, 1])}
    for filename, header, rows in (
        ("games", "block layout rotation seat strategy score rank win length shared threshold", game_csv),
        ("deals", "block number direction layout rotation seat strategy score hearts queen moon voids "
                  "original_q sent_q received_q", hand_csv)):
        with (root / (filename+".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header.split())
            writer.writerows(rows)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    summary = summarize(args.output)
    for name, info in summary["layouts"].items():
        print(name, info["hand_diff"]["score"], info["game_diff"]["win"])


if __name__ == "__main__":
    main()
