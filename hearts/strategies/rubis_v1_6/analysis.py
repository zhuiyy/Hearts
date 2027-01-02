"""Replay every deal. Aggregate per-seat outcomes on equal-weight E05 layouts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from hearts.core.deal import Deal
from hearts.core.passing import Pass
from hearts.core.play import Play
from hearts.core.player import Player, PlayerState
from hearts.core.results import rank_scores
from ..random.API import RandomStrategy
from ..rubis_v1.memory import CARDS
from hearts.evaluation.experiments.archive import matches_snapshot
from hearts.evaluation.experiments.e05 import analysis as e05_analysis, collect as e05
from ..win7.API import Win7Strategy
from .API import lone_collector
from .tournament import (BASELINE, FIXED, HERE, OPPONENTS, ROOT, RULES, SEED,
                         baseline_available, config, deck_seed, path_for, previous_rows, read)

HAND = ("raw", "score", "hearts", "queen", "moon")
GAME = ("win", "rank", "final")
LABELS = {"WRRR": "3 家 V1.6", "WWRR": "2 家相邻", "WRWR": "2 家对坐", "RWWW": "1 家 V1.6"}
NAMES = {"win7": "Win7", "v15": "V1.5", "random": "Random"}


def verify(row, opponent, order, b, n):
    # Preserve the random opponent's RNG all the way through its settlement choice.
    players = []
    for seat, kind in enumerate(order):
        agent = (RandomStrategy(e05.stream_seed(SEED, b, n, seat, "random"))
                 if opponent == "random" and kind == "W" else Win7Strategy())
        players.append(Player(PlayerState(seat), agent))
    deal = Deal(players, RULES, deck_seed(b, n), n)
    deal.deal_cards()
    if row["passes"]:
        passes = [tuple(CARDS[c] for c in p) for p in row["passes"]]
        if opponent != "v15":
            for i, kind in enumerate(order):
                if kind == "W" and players[i].choose_pass(deal.get_observation(i)) != passes[i]:
                    raise ValueError("opponent pass mismatch")
        Pass.execute(deal.state, RULES, passes)
    deal.start_play()
    events = iter(row["defence"])
    changes = []
    for t, (leader, *cards, winner) in enumerate(row["tricks"], 1):
        trick = deal.state.tricks[-1]
        for j, k in enumerate(cards):
            seat = (leader+j) % 4
            obs = deal.get_observation(seat)
            if order[seat] == "W" and opponent != "v15":
                if players[seat].choose_play(obs) != CARDS[k]:
                    raise ValueError("opponent play mismatch")
            elif order[seat] == "R" and lone_collector(obs) is not None and len(obs.legal_cards) > 1:
                s, number, plain, acted, p0, p1 = next(events)
                if ((s, number, acted) != (seat, t, k) or CARDS[plain] not in obs.legal_cards
                        or not 0 <= p0 <= p1 <= 1):
                    raise ValueError("incorrect defence log")
                if plain != acted:
                    if p1 <= p0:
                        raise ValueError("bonus did not prefer the substituted action")
                    hearts = sum(26 <= x < 39 for x in cards)
                    own = hearts if winner == seat else 0
                    split = hearts > 0 and winner != lone_collector(obs)
                    changes.append((seat, t, plain, acted, p0, p1, own, split))
            Play.execute(deal.state, RULES, seat, CARDS[k])
        if trick.winner != winner:
            raise ValueError("incorrect trick winner")
    result = deal.settle()
    if (next(events, None) is not None or list(result.score_deltas) != row["scores"]
            or result.moon_shooter != row["moon"] or row["settlement"] != result.settlement_choice):
        raise ValueError("incorrect recorded result or defence count")
    return changes


def sides(x, order):
    return np.array([np.mean([x[i] for i, s in enumerate(order) if s == k], axis=0) for k in "RW"])


def metrics(row, order):
    hearts, queen = [0]*4, [0]*4
    for _, *cards, winner in row["tricks"]:
        hearts[winner] += sum(26 <= x < 39 for x in cards)
        queen[winner] += int(49 in cards)
    return sides([[hearts[s]+13*queen[s], row["scores"][s], hearts[s], queen[s], int(s == row["moon"])]
                  for s in range(4)], order)


def collect(root, opponent, blocks):
    h = np.empty((4, blocks, FIXED, 4, 2, len(HAND)))
    g = np.empty((4, blocks, 4, 2, len(GAME)))
    old = np.empty_like(h) if opponent == "win7" else None
    count = Counter()
    forks, games = [], []
    for b in range(1, blocks+1):
        for idx, layout in enumerate(e05.LAYOUTS):
            for rot in range(4):
                order = e05.seats(layout, rot)
                scores, rows, length = [0]*4, [], None
                baseline = previous_rows(b, layout, rot) if opponent == "win7" else []
                if len(baseline) < FIXED:
                    old = None
                while length is None or len(rows) < FIXED:
                    n = len(rows)+1
                    row = read(path_for(root, opponent, b, n, layout, rot))
                    changed = verify(row, opponent, order, b, n)
                    count["replayed"] += 1
                    rows.append(row)
                    if length is None:
                        scores = [a+delta for a, delta in zip(scores, row["scores"], strict=True)]
                        if max(scores) >= RULES.game.score_limit:
                            length = n
                    if n > FIXED:
                        continue
                    h[idx, b-1, n-1, rot] = metrics(row, order)
                    count["choices"] += len(row["defence"])
                    count["changed"] += len(changed)
                    count["changed_deals"] += bool(changed)
                    count["active_deals"] += bool(row["defence"])
                    count["added_to_others"] += row["settlement"] == "add_to_others"
                    if row["moon"] is not None:
                        count["moon_"+order[row["moon"]]] += 1
                    for action in changed:
                        count["one_heart"] += action[-2] == 1
                        count["multiple"] += action[-2] > 1
                        count["breaks"] += action[-1]
                        forks.append([opponent, b, n, layout, rot, *action])
                    if old is not None:
                        source = baseline[n-1]
                        if source["seed"] != row["seed"] or source["passes"] != row["passes"]:
                            raise ValueError("old panel has different cards")
                        old[idx, b-1, n-1, rot] = metrics(source, order)
                        prev, now = source["moon"], row["moon"]
                        prev_w = prev is not None and order[prev] == "W"
                        now_w = now is not None and order[now] == "W"
                        count["old_W"] += prev_w
                        count["prevented_W"] += prev_w and not now_w
                        count["new_W"] += now_w and not prev_w
                        if prev_w:
                            key = ("no_choice" if not row["defence"] else
                                   "same_action" if not changed else "still_moon" if now_w else "blocked")
                            count["old_W_"+key] += 1
                        if bool(changed) != (row["tricks"] != source["tricks"]):
                            raise ValueError("history diverged without a defence change")
                ranks = rank_scores(tuple(scores))
                winners = [i for i, r in enumerate(ranks) if r == 1]
                count["ties"] += len(winners) > 1
                e05_analysis.validate_match(
                    dict(length=length, deals=rows, scores=scores, ranks=list(ranks), winners=winners),
                    [deck_seed(b, k+1) for k in range(len(rows))], FIXED)
                g[idx, b-1, rot] = sides([[int(r == 1), r, s] for r, s in zip(ranks, scores)], order)
                games.append([opponent, b, layout, rot, order, length, *scores, *ranks])
    # Average rotations before computing intervals. Each fixed index is one original deck.
    return (h.mean(3).reshape(4, -1, 2, len(HAND)), g.mean(2),
            old.mean(3).reshape(4, -1, 2, len(HAND)) if old is not None else None,
            count, games, forks)


def summary(h, g, old):
    out = {}
    for i, name in enumerate((*e05.LAYOUTS, "balanced")):
        def select(table):
            return table.mean(0) if name == "balanced" else table[i]

        hand, game = select(h), select(g)
        strata = np.arange(len(hand)) % 4

        def contrast(diff):
            return {k: e05_analysis.estimate(xs, strata) for k, xs in zip(HAND, diff.T)}

        item = dict(gap=contrast(hand[:, 1]-hand[:, 0]))
        for j, who in enumerate(("v16", "opponent")):
            item[who] = {**dict(zip(HAND, hand[:, j].mean(0).tolist())),
                         **dict(zip(GAME, game[:, j].mean(0).tolist()))}
        if old is not None:
            prev = select(old)
            item["vs_previous"] = contrast(hand[:, 0]-prev[:, 0])
            item["old_v15"] = dict(zip(HAND, prev[:, 0].mean(0).tolist()))
            item["old_win7"] = dict(zip(HAND, prev[:, 1].mean(0).tolist()))
        out[name] = item
    return out


def compare_defence(root, opponent, blocks, output):
    """Compare both V1.6 policies on the same fixed decks, distinct from the V1.5 control."""
    counts = Counter()
    cases = []
    gifts = []
    gap_by_action = Counter()
    fields = ("raw", "score", "opponent_score", "gap", "opponent_moon_per_table")
    # Collapse repeated layouts and rotations before estimating paired uncertainty.
    deltas = np.zeros((blocks, FIXED, len(fields)))
    for b in range(1, blocks+1):
        for n in range(1, FIXED+1):
            for layout in e05.LAYOUTS:
                for rot in range(4):
                    key = (opponent, b, n, layout, rot)
                    before, after = (read(path_for(folder, *key)) for folder in (BASELINE, root))
                    if any(before[k] != after[k] for k in ("seed", "passes", "number")):
                        raise ValueError(f"unpaired defence comparison: {key}")
                    order = e05.seats(layout, rot)
                    old, new = (order[r["moon"]] if r["moon"] is not None else "-" for r in (before, after))
                    for side in "RW":
                        counts[f"old_{side}"] += old == side
                        counts[f"kept_{side}"] += old == new == side
                        counts[f"lost_{side}"] += old == side and new != side
                        counts[f"added_{side}"] += old != side and new == side
                    diff = metrics(after, order)-metrics(before, order)
                    deltas[b-1, n-1] += (diff[0, 0], diff[0, 1], diff[1, 1], diff[1, 1]-diff[0, 1],
                                          int(new == "W")-int(old == "W"))
                    fork = ("", "", "", "")
                    for t, (left, right) in enumerate(zip(before["tricks"], after["tricks"], strict=True), 1):
                        if left == right:
                            continue
                        j = next(j for j in range(1, 5) if left[j] != right[j])
                        seat = (left[0]+j-1) % 4
                        if order[seat] != "R" or not any(e[:2] == [seat, t] for e in after["defence"]):
                            raise ValueError(f"unexpected first divergence: {key}")
                        fork = (t, seat, left[j], right[j])
                        counts["different_deals"] += 1
                        # Only the first divergence shares a decision context across versions.
                        plain = next(e[2] for e in after["defence"] if e[:2] == [seat, t])
                        gap = diff[1, 1]-diff[0, 1]
                        if j > 1 and not 26 <= left[j] < 39 and 26 <= right[j] < 39:
                            collector = next(tr[-1] for tr in before["tricks"][:t-1]
                                             if 49 in tr[1:5])
                            old_split = left[-1] != collector and any(26 <= c < 39 for c in left[1:5])
                            new_split = right[-1] != collector
                            cost = after["scores"][seat] - before["scores"][seat]
                            counts["first_gift"] += 1
                            counts["gift_split"] += new_split
                            counts["gift_already_split"] += new_split and old_split
                            counts["gift_stopped_moon"] += new_split and old != "-"
                            gap_by_action["first_gift"] += gap
                            gifts.append((*key, order, *fork, collector, right[-1], old_split,
                                          new_split, old, new, cost, gap))
                        elif right[j] == plain:
                            counts["return_to_base"] += 1
                            gap_by_action["return_to_base"] += gap
                        else:
                            counts["other"] += 1
                            gap_by_action["other"] += gap
                        break
                    if old != "-" or new != "-":
                        cases.append((*key, order, old, new, before["moon"], after["moon"], *fork))
    with (output / f"{opponent}_moons.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("opponent block deal layout rotation seats old_side new_side old_shooter "
                         "new_shooter first_trick first_seat old_card new_card").split())
        writer.writerows(cases)
    with (output / f"{opponent}_gifts.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("opponent block deal layout rotation seats trick seat old_card new_card "
                         "collector winner old_split new_split old_moon new_moon "
                         "giver_score_delta gap_delta").split())
        writer.writerows(gifts)
    paired = deltas.reshape(-1, len(fields)) / (len(e05.LAYOUTS)*4)
    strata = np.arange(len(paired)) % 4
    size = blocks * FIXED * len(e05.LAYOUTS) * 4
    return dict(totals=counts, gap_contribution={k: v/size for k, v in gap_by_action.items()},
                change={k: e05_analysis.estimate(x, strata)
                        for k, x in zip(fields, paired.T, strict=True)})


def run(root, blocks, opponents, output):
    saved = json.loads((root / "config.json").read_text(encoding="utf-8"))
    previous = root.resolve() == BASELINE.resolve() and baseline_available(for_analysis=True)
    if not previous and not matches_snapshot(saved, json.loads(json.dumps(config()))):
        raise ValueError("policy snapshot or environment changed")
    if len({deck_seed(b, n) for b in range(1, blocks+1) for n in range(1, FIXED+1)}) != blocks*FIXED:
        raise ValueError("repeated deck seed")
    if output.resolve() == (HERE / "data" / BASELINE.name).resolve():
        raise ValueError("use a separate directory for new summaries")
    output.mkdir(parents=True, exist_ok=True)
    for opp in opponents:
        h, g, old, count, games, forks = collect(root, opp, blocks)
        report = dict(seed=SEED, blocks=blocks, fixed=FIXED, opponent=opp,
                      defence=saved["defence"],
                      totals=count, layouts=summary(h, g, old))
        if not previous and baseline_available(for_analysis=True) and all(
            path_for(BASELINE, opp, b, n, layout, r).exists()
            for b in range(1, blocks+1) for n in range(1, FIXED+1)
            for layout in e05.LAYOUTS for r in range(4)
        ):
            report["vs_own_heart_4"] = compare_defence(root, opp, blocks, output)
        if forks:
            observed = count["one_heart"] + count["multiple"] if previous else count["breaks"]
            report["changed_action_rates"] = {
                "original_estimate": float(np.mean([r[-4] for r in forks])),
                "chosen_estimate": float(np.mean([r[-3] for r in forks])),
                "chosen_observed": observed/len(forks),
            }
        (output / f"{opp}.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        for name, header, rows in (
            ("games", "opponent block layout rotation seats length score0 score1 score2 score3 rank0 rank1 rank2 rank3", games),
            ("changes", "opponent block deal layout rotation seat trick original played p_original p_played hearts split", forks)
        ):
            with (output / f"{opp}_{name}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header.split())
                writer.writerows(rows)
        print(opp, count, report["layouts"]["balanced"]["gap"]["score"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=list(OPPONENTS))
    args = parser.parse_args()
    output = args.output or HERE / "data" / args.input.name
    run(args.input, args.blocks, args.opponents, output)
