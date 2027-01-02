"""Replay lower-heart discards on the fixed Win7 moons against V1.6 A."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from hearts.core.card import QUEEN_OF_SPADES, Card, Suit
from hearts.core.observation import PrivateObservation
from hearts.core.play import Play
from .. import analysis, tournament as panel
from ..API import lone_collector
from ...rubis_v1.memory import CARDS, CARD_INDEX


def lower_hearts(obs: PrivateObservation, proposed: Card) -> list[int]:
    if proposed.suit != Suit.HEARTS:
        return []
    trick = obs.public.tricks[-1]
    if not trick.plays or trick.lead_suit == Suit.HEARTS:
        return []
    return sorted(CARD_INDEX[c] for c in obs.legal_cards
                  if c.suit == Suit.HEARTS and c.rank < proposed.rank)


def replacement(obs: PrivateObservation, proposed: Card, mode: str, target: int | None) -> Card:
    if mode == "control" or lone_collector(obs) is None:
        return proposed
    lower = lower_hearts(obs, proposed)
    if mode == "single":
        if target not in lower:
            raise ValueError("expected an eligible lower heart")
        return CARDS[target]
    if lower and mode == "lowest":
        return CARDS[lower[0]]
    if lower and mode == "keep_max":
        if not any(c.suit == Suit.HEARTS and c.rank > proposed.rank for c in obs.hand):
            return CARDS[lower[-1]]
    return proposed


def dominates(hands: list[list[Card]], leader: int) -> bool:
    """Post-hoc sufficient condition for every remaining lead to win."""
    return all(x.suit != y.suit or x.rank > y.rank
               for x in hands[leader] for seat, hand in enumerate(hands)
               if seat != leader for y in hand)


def replay(key: tuple, row: dict, passes: dict, mode: str, start: int,
           target: int | None = None) -> dict:
    deal = panel.make_deal("win7", *key, passes)
    sent = [[CARD_INDEX[c] for c in p.cards] for p in deal.state.passing]
    if (deal.state.seed, sent) != (row["seed"], row["passes"]):
        raise ValueError("wrong deal or exchange")
    edits, opportunities, events = [], [], []
    for index in range(52):
        seat = deal.state.current_seat
        obs = deal.get_observation(seat)
        policy = deal.players[seat].strategy
        original = row["tricks"][index // 4][index % 4 + 1]
        if not isinstance(policy, panel.PairedPlayer):
            card = policy.choose_play(obs)
        elif index < start:
            # Only reuse a prefix already verified by a full control run.
            panel.advance(policy.agent, obs)
            card = CARDS[original]
        else:
            proposed, event = panel.score_action(policy.agent, obs)
            if not edits and CARD_INDEX[proposed] != original:
                raise ValueError("proposal differs before intervention")
            if event:
                events.append(event)
                lower = lower_hearts(obs, proposed)
                if lower:
                    opportunities.append([index, seat, CARD_INDEX[proposed], lower])
            if mode == "single" and index != start:
                card = proposed
            else:
                card = replacement(obs, proposed, mode, target)
            if card != proposed:
                edits.append([index, seat, CARD_INDEX[proposed], CARD_INDEX[card]])
        if not edits and CARD_INDEX[card] != original:
            raise ValueError("unexplained deviation from control")
        Play.execute(deal.state, panel.RULES, seat, card)
    result = deal.settle()
    if mode == "control" and (events != row["defence"] or result.moon_shooter != row["moon"]
                              or list(result.score_deltas) != row["scores"]):
        raise ValueError("control differs from archive")
    if mode == "single" and len(edits) != 1:
        raise ValueError("incorrect single intervention")
    return dict(mode=mode, start=start, edits=edits, opportunities=opportunities,
                outcome=panel.e05.record(deal.history))


def examine(item: tuple) -> dict:
    name, key, row = item
    order = panel.e05.seats(*key[2:])
    analysis.verify(row, "win7", order, *key[:2])
    queen = next(i for i, tr in enumerate(row["tricks"], 1)
                 if CARD_INDEX[QUEEN_OF_SPADES] in tr[1:5])
    hands = [[CARDS[tr[1 + (s - tr[0]) % 4]] for tr in row["tricks"][queen:]]
             for s in range(4)]
    shooter = row["moon"]
    locked = queen < 13 and row["tricks"][queen - 1][-1] == shooter and dominates(hands, shooter)
    runs, passes = [], {}
    if row["defence"]:
        control = replay(key, row, passes, "control", 0)
        runs.append(control)
        for mode in ("lowest", "keep_max"):
            runs.append(replay(key, row, passes, mode, 4 * queen))
        for index, seat, original, lower in control["opportunities"]:
            for target in lower:
                run = replay(key, row, passes, "single", index, target)
                if run["edits"] != [[index, seat, original, target]]:
                    raise ValueError("single intervention changed the wrong action")
                runs.append(run)
        if locked and any(r["outcome"]["moon"] != shooter for r in runs):
            raise ValueError("unexpected loss with dominant remaining cards")
    return dict(case=name, order=order, shooter=shooter, queen=queen, locked=locked,
                decisions=len(row["defence"]), runs=runs)


def run(output: Path, cases: list[str], workers: int) -> None:
    cfg = json.loads((panel.ROOT / "config.json").read_text(encoding="utf-8"))
    if not panel.matches_panel(cfg):
        raise ValueError("expected the matching V1.6 A snapshot")
    jobs = []
    for key in product(range(1, 5), range(1, panel.FIXED + 1), panel.e05.LAYOUTS, range(4)):
        b, n, layout, rot = key
        row = panel.read(panel.path_for(panel.ROOT, "win7", *key))
        order = panel.e05.seats(layout, rot)
        if row["moon"] is not None and order[row["moon"]] == "W":
            jobs.append((f"{b}-{n:02}-{layout}-{rot}", key, row))
    if len(jobs) != 19 or sum(bool(row["defence"]) for _, _, row in jobs) != 11:
        raise ValueError("wrong set of moon cases")
    if cases:
        jobs = [job for job in jobs if job[0] in cases]
        if len(jobs) != len(cases):
            raise ValueError("unknown or duplicate case")
    output.mkdir(parents=True, exist_ok=False)
    cfg["experiment"] = sha256(Path(__file__).read_bytes()).hexdigest()
    cfg["cases"] = [job[0] for job in jobs]
    (output / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(examine, jobs):
            name, runs = result["case"], result["runs"]
            (output / f"{name}.json").write_text(json.dumps(result), encoding="utf-8")
            print(name, "decisions", result["decisions"], "locked", result["locked"],
                  "branches", len(runs[1:]), "stopped",
                  sum(r["outcome"]["moon"] is None for r in runs[1:]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.case, args.workers)
