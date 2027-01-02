"""Trace heart honors in archived hands. No strategies are called."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev

from scipy.stats import binomtest, t

from hearts.core.deck import Deck
from .. import tournament as panel
from ...rubis_v1.memory import CARD_INDEX

HONORS = {36, 37, 38}
HEARTS = set(range(26, 39))
QUEEN = 49


def _shape(hand):
    return [sum(x // 13 == s for x in hand) for s in range(4)]


def _hcp(hand):
    return sum(max(0, x % 13 - 8) for x in hand)


def _metrics(before, sent, after, plays, tricks):
    hand = after.copy()
    first_void = 0 if 0 in _shape(hand) else None
    first_discard = 14
    for i, (card, trick) in enumerate(zip(plays, tricks, strict=True), 1):
        if card // 13 != trick[1] // 13:
            if any(x // 13 == trick[1] // 13 for x in hand):
                raise ValueError("failed to follow suit")
            first_discard = min(first_discard, i)
        hand.remove(card)
        if first_void is None and 0 in _shape(hand):
            first_void = i
    shape = _shape(after)
    return dict(
        sent_high=len(sent & HONORS), sent_hcp=_hcp(sent),
        sent_pair=max(_shape({x for x in sent if x % 13 >= 10})) >= 2,
        cleared=any(a and not b for a, b in zip(_shape(before), _shape(before - sent))),
        void=0 in shape, singletons=shape.count(1), longest=max(shape),
        first_void=first_void, discard_by_5=first_discard <= 5, never_discard=first_discard == 14,
        pre_hcp=_hcp(before), post_hcp=_hcp(after), high=bool(after & HONORS),
        two_high=len(after & HONORS) >= 2, heart_void=not shape[2],
    )


def _trace(name, order, row, hands):
    collectors, queen, chances = set(), False, []
    played = {}
    split = None
    for number, (leader, *cards, winner) in enumerate(row["tricks"], 1):
        lead = cards[0]
        top, owner = lead, leader
        for j, card in enumerate(cards):
            seat = (leader + j) % 4
            if j > 0 and lead in HEARTS and order[seat] == "R" and collectors == {owner}:
                options = hands[seat] & HEARTS
                high = [x for x in options & HONORS if x > top]
                if high and min(options) < top:
                    chances.append(dict(
                        case=name, trick=number, seat=seat, queen=queen, top=top,
                        collector=order[owner], position=j + 1,
                        high=sorted(high), played=card, covered=card > top,
                        collector_won=winner == owner, moon=row["moon"] == owner,
                    ))
            if card // 13 == lead // 13 and card > top:
                top, owner = card, seat
            if card in HONORS:
                played[card] = [seat, number, lead]
            hands[seat].remove(card)
        if owner != winner:
            raise ValueError("wrong trick winner")
        if set(cards) & HEARTS or QUEEN in cards:
            if len(collectors) == 1 and winner not in collectors:
                first = next(iter(collectors))
                if order[first] == "W" and order[winner] == "R":
                    split = top
            collectors.add(winner)
        queen |= QUEEN in cards
    shooter = next(iter(collectors)) if len(collectors) == 1 else None
    if shooter != row["moon"] or any(hands) or set(played) != HONORS:
        raise ValueError("incomplete or inconsistent archive")
    return played, chances, split


def _read_panel():
    cfg = json.loads((panel.ROOT / "config.json").read_text(encoding="utf-8"))
    if not panel.matches_panel(cfg):
        raise ValueError("different V1.6 snapshot")
    seats, cases, chances, splits = [], [], [], []
    passes = {}
    for b, n in product(range(1, 5), range(1, panel.FIXED + 1)):
        direction = panel.RULES.passing.direction_for(n)
        deck = Deck.standard()
        seed = panel.deck_seed(b, n)
        deck.shuffle(Random(seed))
        initial = [set() for _ in range(4)]
        for i in range(52):
            initial[i % 4].add(CARD_INDEX[deck.draw()])
        for layout, rot in product(panel.e05.LAYOUTS, range(4)):
            name = f"{b}-{n:02}-{layout}-{rot}"
            order = panel.e05.seats(layout, rot)
            row = panel.read(panel.path_for(panel.ROOT, "win7", b, n, layout, rot))
            if (row["number"], row["seed"], row["direction"]) != (n, seed, direction.value):
                raise ValueError("unpaired panel")
            sent = list(map(set, row["passes"])) or [set() for _ in range(4)]
            post, players = [], []
            for s, kind in enumerate(order):
                key = (b, n, s, kind)
                src = next(i for i in range(4) if direction.receiver(i) == s)
                if (not sent[s] <= initial[s] or len(sent[s]) != (0 if src == s else 3)
                        or passes.setdefault(key, sent[s]) != sent[s]):
                    raise ValueError("unexpected exchange")
                hand = (initial[s] - sent[s]) | sent[src]
                post.append(hand)
                plays = [tr[1 + (s - tr[0]) % 4] for tr in row["tricks"]]
                if set(plays) != hand or len(plays) != 13:
                    raise ValueError("hand mismatch")
                metrics = _metrics(initial[s], sent[s], hand, plays, row["tricks"])
                seats.append(dict(deck=(b, n), kind=kind, moon=s == row["moon"],
                                  passing=bool(sent[s]), source=order[src] if src != s else "-",
                                  received=bool(sent[src] & HONORS), metrics=metrics))
                players.append(dict(before=sorted(initial[s]), sent=sorted(sent[s]),
                                    source=src, after=sorted(hand)))
            uses, decisions, split = _trace(name, order, row, post)
            chances.extend(decisions)
            if split is not None:
                splits.append(split)
            shooter = row["moon"]
            if shooter is not None and order[shooter] == "W":
                cases.append(dict(case=name, order=order, shooter=shooter, players=players,
                                  uses=uses, focus=bool(row["defence"])))
    return seats, cases, chances, splits, passes


def _pass_comparison(passes):
    counts = defaultdict(Counter)
    decks = defaultdict(int)
    for (b, n, seat, kind), w in passes.items():
        if not w or kind != "W":
            continue
        r = passes[b, n, seat, "R"]
        decks[b, n] += len(w & HONORS) - len(r & HONORS)
        for card in (w | r) & HONORS:
            counts[card]["both" if card in w & r else "W" if card in w else "R"] += 1
    counts["per_deck"] = Counter("W" if v > 0 else "R" if v < 0 else "tie"
                                 for v in decks.values())
    for c in counts.values():
        c["p"] = binomtest(c["W"], c["W"] + c["R"]).pvalue
    return counts


def _summary(seats):
    result = {key: mean(s["metrics"][key] for s in seats) for key in seats[0]["metrics"]}
    return dict(n=len(seats), **result)


def _paired(seats):
    groups = defaultdict(list)
    for s in seats:
        if s["passing"]:
            groups[s["deck"], s["kind"]].append(s)
    result = {}
    decks = sorted({k[0] for k in groups})

    def by_deck(deck, kind, key):
        return mean(s["metrics"][key] for s in groups[deck, kind])

    for key in seats[0]["metrics"]:
        x = [by_deck(d, "W", key) - by_deck(d, "R", key) for d in decks]
        radius = t.ppf(.975, len(x) - 1) * stdev(x) / len(x)**.5
        result[key] = [mean(x), mean(x) - radius, mean(x) + radius]
    return result


def _extra(path):
    """Only emit aggregate counts. Do not infer play after a claim."""
    high = {"HA", "HK", "HQ"}
    games = json.loads(path.read_text(encoding="utf-8"))
    result = Counter(games=len(games))
    for g in games:
        scores = g["result"]["roundScores"]
        if sorted(scores.values()) != [0, 26, 26, 26]:
            continue
        shooter = next(k for k, v in scores.items() if v == 0)
        roles = {str(p["uid"]): p["role"] for p in g["players"]}
        dest = g["initial"]["passTargets"]
        sent = {str(a["player"]): set(a["cards"]) for a in g["passes"]}
        incoming = {str(v): sent[k] for k, v in dest.items()}
        before = {k: set(v) for k, v in g["initial"]["hands"].items()}
        after = {k: set(v) for k, v in g["hands_after_pass"].items()}
        for seat in roles:
            if after[seat] != (before[seat] - sent.get(seat, set())) | incoming.get(seat, set()):
                raise ValueError("extra exchange mismatch")
        result["moon"] += 1
        result["human"] += roles[shooter] == "human"
        result["claims"] += bool(g["claim"])
        result["had_high"] += bool(high & before[shooter])
        result["kept"] += len(high & before[shooter] & after[shooter])
        result["sent"] += len(high & sent.get(shooter, set()))
        result["post_high"] += bool(high & after[shooter])
        result["received"] += bool(high & incoming.get(shooter, set()))
        for seat, target in dest.items():
            if str(target) == shooter:
                for c in high & sent[seat]:
                    result["from_" + roles[seat] + "_" + c] += 1
        for tr in g["tricks"]:
            for move in tr["plays"]:
                seat, c = str(move["uid"]), move["card"]
                after[seat].remove(c)
                if c in high:
                    side = "shooter" if seat == shooter else "other"
                    action = "discard" if tr["plays"][0]["card"][0] != "H" else "heart"
                    result[side + "_" + action] += 1
        for seat, hand in after.items():
            if hand != set(g["remaining_hands"][seat]):
                raise ValueError("extra remainder mismatch")
            result["unplayed_" + ("shooter" if seat == shooter else "other")] += len(hand & high)
    return result


def audit(extra: Path | None = None) -> dict:
    seats, cases, chances, splits, passes = _read_panel()
    win = [s for s in seats if s["kind"] == "W"]
    if (len(seats), len(win), len(cases), sum(c["focus"] for c in cases)) != (3072, 1536, 19, 11):
        raise ValueError("expected the four fixed blocks of V1.6 A against Win7")
    result = dict(
        seed=panel.SEED, cards="CDHS, 2 to A, zero based",
        passing=_pass_comparison(passes), paired_w_minus_r=_paired(seats),
        passing_groups={k: _summary([s for s in seats if s["passing"] and s["kind"] == k])
                            for k in "WR"},
        shooters=_summary([s for s in win if s["moon"]]),
        others=_summary([s for s in win if not s["moon"]]),
        incoming=Counter(f'{s["source"]}_{s["received"]}_{s["moon"]}' for s in win),
        first_split=Counter(splits), chances=chances, cases=cases,
    )
    if extra is not None:
        result["extra"] = _extra(extra)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.extra), indent=2))
