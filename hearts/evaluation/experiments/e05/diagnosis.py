"""Replay the Rubis seat vs three win7s. Compare predicted and realized queen risk."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hearts.core.card import QUEEN_OF_SPADES, Suit
from hearts.core.deal import Deal
from hearts.core.passing import Pass
from hearts.core.play import Play
from hearts.core.player import Player, PlayerState
from hearts.strategies.rubis_v1.API import RubisV1
from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX
from hearts.strategies.win7.API import Win7Strategy
from .collect import ROOT, PARAMETERS, record, stream_seed
from .analysis import RULES, estimate, features, read_block

HEADER = ("block", "number", "seat", "trick", "position", "card", "w_card", "risk",
          "actual", "q_can_discard", "loss", "w_card_loss")
SWAP = ("block", "number", "seat", "trick", "card", "w_card",
        "score", "new_score", "queen", "new_queen", "hearts", "new_hearts", "moon", "new_moon")


def prepare(row, seat, play_seed):
    agent = RubisV1(seed=play_seed, **PARAMETERS)
    players = tuple(Player(PlayerState(i), agent if i == seat else Win7Strategy()) for i in range(4))
    deal = Deal(players, RULES, row["seed"], row["number"])
    deal.deal_cards()
    Pass.execute(deal.state, RULES, [tuple(CARDS[c] for c in p) for p in row["passes"]])
    deal.start_play()
    return deal, agent


def replace_one_lead(row, seat, play_seed, event):
    deal, agent = prepare(row, seat, play_seed)
    for _ in range((event[3]-1)*4):
        deal.play_next()
    obs = deal.get_observation(seat)
    # Consume the original V1 draw before substituting just this one action.
    if agent.choose_play(obs) != CARDS[event[5]] or Win7Strategy().choose_play(obs) != CARDS[event[6]]:
        raise ValueError("lead mismatch")
    Play.execute(deal.state, RULES, seat, CARDS[event[6]])
    deal.run()
    return record(deal.history)


def inspect(task):
    root, seed, block = task
    events = []
    swaps = []
    for case in read_block(root/"cross", block):
        row, seat = case["RR"], case["seat"]
        number = row["number"]
        play_seed = stream_seed(seed, block, number, seat, "play", seat)
        deal, agent = prepare(row, seat, play_seed)
        start = len(events)
        seen = False
        for index, (leader, *cards, winner) in enumerate(row["tricks"], 1):
            position = (seat-leader) % 4
            for pos, card in enumerate(cards):
                obs = deal.get_observation(seat) if pos == position else None
                deal.play_next()
                # Select only from information available at decision time.
                if (obs and index > 1 and pos < 3 and agent.last_scores and not seen
                        and QUEEN_OF_SPADES not in obs.hand and CARDS[cards[0]].suit != Suit.SPADES):
                    lead = CARDS[cards[0]].suit
                    if CARDS[card].suit == lead and all(
                        CARDS[c].suit != lead or c < card for c in cards[:pos]
                    ):
                        chosen = agent.last_scores[0]
                        win7 = Win7Strategy().choose_play(obs)
                        other = next(s for s in agent.last_scores if s.card == win7)
                        events.append((block, number, seat, index, pos, card, CARD_INDEX[win7],
                                       chosen.trick_risks[seat].pig, int(winner == seat and 49 in cards),
                                       int(49 in cards[pos+1:]), chosen.loss, other.loss))
                seen |= card == 49
        deal.settle()
        if json.loads(json.dumps(record(deal.history))) != row:
            raise ValueError("diagnostic replay diverged")
        event = next((e for e in events[start:] if e[4] == 0 and e[5] != e[6]), None)
        new = replace_one_lead(row, seat, play_seed, event) if event else row
        before, after = features(row)[seat], features(new)[seat]
        action = (event[3], event[5], event[6]) if event else (0, None, None)
        swaps.append((block, number, seat, *action,
                      *(s[k] for k in ("score", "queen", "hearts", "moon") for s in (before, after))))
    return events, swaps


def swap_results(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row[:2], []).append(row)
    if any(len(group) != 4 for group in groups.values()):
        raise ValueError("missing rotation")
    result = dict(changed=sum(bool(row[3]) for row in rows), total=len(rows))
    for j in range(6, len(SWAP), 2):
        values = [sum(r[j+1]-r[j] for r in group)/4 for group in groups.values()]
        result[SWAP[j]] = estimate(values, [number % 4 for _, number in groups])
    return result


def summarize(events):
    result = {}
    for name, rows in [("all", events), *[(str(pos), [e for e in events if e[4] == pos])
                                           for pos in range(3)]]:
        if rows:
            result[name] = dict(n=len(rows), expected=sum(e[7] for e in rows),
                                captured=sum(e[8] for e in rows), discarded=sum(e[9] for e in rows),
                                changed=sum(e[5] != e[6] for e in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [(args.output, config["seed"], i) for i in range(1, config["blocks"]+1)]
        batches = list(pool.map(inspect, tasks))
    events = [e for batch, _ in batches for e in batch]
    swaps = [s for _, rows in batches for s in rows]
    for name, header, rows in (("diagnosis", HEADER, events), ("lead_swap", SWAP, swaps)):
        with (args.output / (name+".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    result = summarize(events)
    result["lead_swap"] = swap_results(swaps)
    (args.output / "diagnosis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
