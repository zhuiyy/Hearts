"""Compare decisions on actual Core deal states against a supplied JS reference."""

import argparse
import json
from pathlib import Path
import subprocess

from hearts.core.card import Card
from hearts.core.deal import Deal
from hearts.core.observation import DealPhase
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.strategies.random.API import RandomStrategy

from .API import Win7Strategy


def code(card: Card) -> str:
    return card.suit.value[0].upper() + "23456789TJQKA"[card.rank - 2]


def examples(deals: int, seed: int):
    rules = RuleSet.standard()
    bot = Win7Strategy()
    for i in range(deals):
        # Mix random trajectories with self-play, cycling all four pass directions.
        players = [
            Player(PlayerState(seat), RandomStrategy(4 * (seed + i) + seat) if i % 8 < 4 else Win7Strategy())
            for seat in range(4)
        ]
        deal = Deal(players, rules, seed + i, i + 1)
        deal.deal_cards()
        if deal.state.phase == DealPhase.PASSING:
            for seat in range(4):
                obs = deal.get_observation(seat)
                yield {"hand": list(map(code, obs.hand))}, list(map(code, bot.choose_pass(obs)))
            deal.pass_cards()
        deal.start_play()
        while deal.state.phase == DealPhase.PLAYING:
            obs = deal.get_observation(deal.state.current_seat)
            tricks = obs.public.tricks
            scores = [0] * 4
            for trick in tricks[:-1]:
                scores[trick.winner] += sum(rules.scoring.points(p.card) for p in trick.plays)
            state = {
                "hand": list(map(code, obs.hand)),
                "history": [code(p.card) for t in tricks[:-1] for p in t.plays],
                "table": [code(p.card) for p in tricks[-1].plays],
                "humanOnly": scores[obs.seat] == 0 and sum(score > 0 for score in scores) == 1,
            }
            yield state, code(bot.choose_play(obs))
            deal.play_next()
        deal.settle()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Path to the trusted hearts-ai.js module")
    parser.add_argument("--deals", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.deals < 1:
        parser.error("--deals must be positive")
    states, actual = zip(*examples(args.deals, args.seed))
    script = """
        const ai = require(process.argv[1]);
        const states = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        const result = states.map(s => s.table ? ai.choosePlay(s) : ai.choosePass(s.hand));
        process.stdout.write(JSON.stringify(result));
    """
    output = subprocess.check_output(
        ["node", "-e", script, str(args.reference.resolve())], input=json.dumps(states), text=True,
    )
    for state, py, js in zip(states, actual, json.loads(output), strict=True):
        if py != js:
            raise AssertionError(f"Python={py}, JS={js}, state={state}")
    plays = sum("table" in state for state in states)
    defence = sum(state.get("humanOnly", False) for state in states)
    print(f"Matched {len(states) - plays} passes and {plays} plays ({defence} with humanOnly).")


if __name__ == "__main__":
    main()
