"""Audit the original Win7 panel and the new one using archived actions only."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from hearts.core.deal import Deal
from hearts.core.passing import Pass
from hearts.core.play import Play
from hearts.core.player import Player, PlayerState
from ...rubis_v1.memory import CARDS, CARD_INDEX, DealMemory
from ...win7.API import Win7Strategy
from . import win7_fresh
from .hold_hearts import dominates, examine, replay
from .trace_high_hearts import HEARTS, HONORS, QUEEN, _trace
from .. import tournament as panel


def _feasible(memory, queen_seat, void):
    # Hall's condition with one capacity per seat. Zero masks are spent cards.
    masks = []
    for card, possible in enumerate(memory.possible_owners):
        if not possible:
            continue
        if card == QUEEN:
            possible &= 1 << queen_seat
        if void and card in HEARTS:
            possible &= ~(1 << queen_seat)
        if not possible:
            return False
        masks.append(possible)
    for subset in range(1, 15):
        capacity = sum(n for i, n in enumerate(memory.remaining_counts) if subset & (1 << i))
        if sum(not (mask & ~subset) for mask in masks) > capacity:
            return False
    return True


def _queen_info(obs, collector):
    table = obs.public.tricks[-1].plays
    if any(CARD_INDEX[p.card] == QUEEN for p in table):
        return dict(location="table", owners=[], danger=True)
    memory = DealMemory()
    memory.update(obs)
    owners = [s for s in range(4) if _feasible(memory, s, False)]
    if not owners:
        raise ValueError("infeasible observation")
    played = {p.seat for p in table} | {obs.seat}
    danger = any(s not in played and _feasible(memory, s, True) for s in owners)
    if len(owners) > 1:
        location = "unknown"
    elif owners[0] == collector:
        location = "collector"
    elif owners[0] == obs.seat:
        location = "self"
    else:
        location = "other"
    return dict(location=location, owners=owners, danger=danger)


def _annotate(row, chances):
    wanted = {(c["trick"], c["seat"]): c for c in chances if not c["queen"]}
    if not wanted:
        return
    players = [Player(PlayerState(i), Win7Strategy()) for i in range(4)]
    deal = Deal(players, panel.RULES, row["seed"], row["number"])
    deal.deal_cards()
    if row["passes"]:
        choices = [tuple(CARDS[c] for c in p) for p in row["passes"]]
        Pass.execute(deal.state, panel.RULES, choices)
    deal.start_play()
    actor, points = None, 0
    for i, (leader, *cards, winner) in enumerate(row["tricks"], 1):
        for j, x in enumerate(cards):
            s = (leader + j) % 4
            event = wanted.pop((i, s), None)
            if event:
                obs = deal.get_observation(s)
                legal = {CARD_INDEX[c] for c in obs.legal_cards}
                if not set(event["high"]) <= legal or min(legal) >= event["top"]:
                    raise ValueError("invalid cover opportunity")
                info = _queen_info(obs, actor)
                # Use the hidden deal only to verify consistency after inference.
                if info["owners"] and not any(
                    CARDS[QUEEN] in deal.state.players[k].hand for k in info["owners"]
                ):
                    raise ValueError("inference excluded actual holder")
                event.update(info, previous_points=points, queen_in_trick=QUEEN in cards,
                             lead=cards[0], collector_seat=actor)
                if QUEEN in cards and not info["danger"]:
                    raise ValueError("incorrect queen exclusion")
            Play.execute(deal.state, panel.RULES, s, CARDS[x])
        if set(cards) & HEARTS:
            actor = winner
            points += len(set(cards) & HEARTS)
    if wanted:
        raise ValueError("missing decision")


def _hand(tricks, seat):
    return {tr[1 + (seat - tr[0]) % 4] for tr in tricks}


def _moon_case(name, row, order):
    tricks, shooter = row["tricks"], row["moon"]
    q = next(i for i, tr in enumerate(tricks, 1) if QUEEN in tr[1:5])
    remaining = [[CARDS[x] for x in _hand(tricks[q:], s)] for s in range(4)]
    locked = q < 13 and dominates(remaining, shooter)
    first = next(i for i, tr in enumerate(tricks, 1) if set(tr[1:5]) & (HEARTS | {QUEEN}))
    discards = []
    for i, (leader, *cards, _) in enumerate(tricks, 1):
        if cards[0] in HEARTS:
            continue
        best = 0
        for j, card in enumerate(cards[1:], 1):
            if card // 13 == cards[0] // 13 and card > cards[best]:
                best = j
            seat = (leader + j) % 4
            if order[seat] != "R" or card not in HONORS:
                continue
            later = tricks[i:]
            lower = sorted(x for x in _hand(later, seat) & HEARTS if x < card)
            covers = []
            for k, tr in enumerate(later, i + 1):
                if tr[1] in HEARTS and card > max(set(tr[1:5]) & HEARTS):
                    covers.append(k)
            discards.append(dict(trick=i, seat=seat, card=card, lower=lower,
                                 covers=covers, sole_before=i > first,
                                 shooter_on_top=(leader + best) % 4 == shooter))
    source = next(s for s in range(4)
                  if panel.RULES.passing.direction_for(row["number"]).receiver(s) == shooter)
    received = row["passes"][source] if row["passes"] else []
    return dict(case=name, order=order, shooter=shooter, queen=q, first=first,
                decisions=len(row["defence"]), locked=locked, discards=discards,
                received=received, sender=order[source] if received else "-",
                hand=sorted(_hand(tricks, shooter)), after=sorted(_hand(tricks[q:], shooter)))


def _gifts(name, row, order):
    if not row["defence"]:
        return
    collector = next(tr[-1] for tr in row["tricks"] if QUEEN in tr[1:5])
    for seat, i, plain, chosen, p0, p1 in row["defence"]:
        leader, *cards, winner = row["tricks"][i-1]
        j = (seat - leader) % 4
        if j and cards[0] not in HEARTS and plain not in HEARTS and chosen in HEARTS:
            if seat == winner or not p1 > p0 or cards[j] != chosen:
                raise ValueError("invalid discard")
            yield dict(case=name, trick=i, seat=seat, original=plain, played=chosen,
                       collector=collector, target=order[collector], winner=winner,
                       split=winner != collector, last=j == 3,
                       only_heart=len(HEARTS & set(cards)) == 1)


def inspect(root: Path, partial: bool = False) -> dict:
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if not panel.matches_panel(cfg):
        raise ValueError("wrong panel")
    chances, cases, gifts = [], [], []
    seeds, totals, splits = set(), Counter(), Counter()
    for b, n, layout, r in product(range(1, 5), range(1, 13), panel.e05.LAYOUTS, range(4)):
        path = panel.path_for(root, "win7", b, n, layout, r)
        if partial and not path.exists():
            continue
        row = panel.read(path)
        if row["seed"] != panel.deck_seed(b, n):
            raise ValueError("unpaired deck")
        seeds.add(row["seed"])
        name = f"{b}-{n:02}-{layout}-{r}"
        order = panel.e05.seats(layout, r)
        totals["rows"] += 1
        gifts.extend(_gifts(name, row, order))
        hands = [_hand(row["tricks"], s) for s in range(4)]
        _, events, split = _trace(name, order, row, hands)
        _annotate(row, events)
        chances.extend(events)
        if split is not None:
            splits[split] += 1
        if row["moon"] is not None:
            who = order[row["moon"]]
            totals[who] += 1
            if who == "W":
                cases.append(_moon_case(name, row, order))
    if not partial and (totals["rows"] != 768 or len(seeds) != 48):
        raise ValueError("incomplete panel")
    return dict(seed=panel.SEED, totals=totals, cases=cases, decisions=chances,
                first_split=splits, gifts=gifts)


def check_holds(root: Path, output: Path, cases: list[dict]) -> None:
    """Continue only unresolved late positions. Keep diagnostics out of the panel."""
    output.mkdir(parents=True, exist_ok=True)
    cfg = (root / "config.json").read_bytes()
    marker = output / "config.json"
    if marker.exists() and marker.read_bytes() != cfg:
        raise ValueError("hold checks from another panel")
    if not marker.exists():
        marker.write_bytes(cfg)
    for case in cases:
        if not case["decisions"] or case["locked"]:
            continue
        name = case["case"]
        target = output / f"{name}.json"
        b, n, layout, r = name.split("-")
        key = int(b), int(n), layout, int(r)
        row = panel.read(panel.path_for(root, "win7", *key))
        if target.exists():
            saved = json.loads(target.read_text(encoding="utf-8"))
            original = saved["runs"][0]["outcome"]
            if any(row[k] != v for k, v in original.items()):
                raise ValueError("control mismatch")
            continue
        result = examine((name, key, row))
        tmp = target.with_suffix(".part")
        tmp.write_text(json.dumps(result), encoding="utf-8")
        tmp.replace(target)
        runs = result["runs"]
        print(name, len(runs) - 1, "alternatives", sum(
            x["outcome"]["moon"] is None for x in runs[1:]
        ), "splits", flush=True)


def ace_checks(root: Path) -> list[dict]:
    """One discard per deal. Start from all matching positions, including non-moons."""
    trials = []
    for b, n, layout, r in product(range(1, 5), range(1, 13), panel.e05.LAYOUTS, range(4)):
        key = b, n, layout, r
        row = panel.read(panel.path_for(root, "win7", *key))
        order = panel.e05.seats(layout, r)
        for seat, i, _, card, *_ in row["defence"]:
            tr = row["tricks"][i - 1]
            if card != 38 or tr[1] in HEARTS or (seat - tr[0]) % 4 != 3:
                continue
            collector = next(t[-1] for t in row["tricks"][:i - 1] if QUEEN in t[1:5])
            lower = sorted(_hand(row["tricks"][i:], seat) & HEARTS)
            if tr[-1] != collector or not lower:
                continue
            cache, start = {}, 4 * i - 1
            alternatives = {}
            for target in sorted({lower[0], lower[-1]}):
                run = replay(key, row, cache, "single", start, target)
                if run["edits"] != [[start, seat, 38, target]]:
                    raise ValueError("wrong ace replacement")
                alternatives[target] = run["outcome"]
            trials.append(dict(
                case=f"{b}-{n:02}-{layout}-{r}", order=order, seat=seat, trick=i,
                collector=collector, original=row["scores"], moon=row["moon"],
                small=alternatives[lower[0]], second=alternatives[lower[-1]],
            ))
    return trials


def _spot_check(name, trick, seat, target):
    b, n, layout, r = name.split("-")
    key = int(b), int(n), layout, int(r)
    row = panel.read(panel.path_for(win7_fresh.ROOT, "win7", *key))
    start = 4 * (trick - 1) + (seat - row["tricks"][trick - 1][0]) % 4
    deal = panel.make_deal("win7", *key, {})
    if [[CARD_INDEX[c] for c in p.cards] for p in deal.state.passing] != row["passes"]:
        raise ValueError("different exchange")
    for i in range(52):
        s = deal.state.current_seat
        obs = deal.get_observation(s)
        policy = deal.players[s].strategy
        original = row["tricks"][i // 4][1 + i % 4]
        if not isinstance(policy, panel.PairedPlayer):
            card = policy.choose_play(obs)
        elif i < start:
            panel.advance(policy.agent, obs)
            card = CARDS[original]
        else:
            card = policy.agent.choose_play(obs)
        if i <= start and CARD_INDEX[card] != original:
            raise ValueError("prefix mismatch")
        if i == start:
            if s != seat or target == original:
                raise ValueError("invalid intervention")
            card = CARDS[target]
        Play.execute(deal.state, panel.RULES, s, card)
    deal.settle()
    return panel.e05.record(deal.history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--check-holds", type=Path)
    parser.add_argument("--spot-checks", action="store_true")
    parser.add_argument("--ace-checks", action="store_true")
    args = parser.parse_args()
    if args.original:
        source = panel.ROOT
    else:
        win7_fresh.configure()
        source = win7_fresh.ROOT
    data = inspect(source)
    if args.ace_checks:
        if args.spot_checks or args.check_holds:
            parser.error("run the ace checks separately")
        print(json.dumps(ace_checks(source)))
    elif args.spot_checks:
        if args.original or args.check_holds:
            parser.error("spot checks apply only to the new panel, separately from hold checks")
        print(json.dumps({
            "3-01-RWWW-0": _spot_check("3-01-RWWW-0", 8, 0, 37),
            "1-11-RWWW-2": _spot_check("1-11-RWWW-2", 6, 2, 35),
        }))
    elif args.check_holds:
        check_holds(source, args.check_holds, data["cases"])
    else:
        print(json.dumps(data, indent=2))
