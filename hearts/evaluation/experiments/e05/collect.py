"""E05. Paired win7 / Rubis V1 matches with a fixed, uncensored deal panel."""

import argparse
import gzip
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from hearts.core.deal import Deal
from hearts.core.game import Game
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.strategies.rubis_v1.API import RubisV1
from hearts.strategies.rubis_v1.memory import CARD_INDEX
from hearts.strategies.rubis_v1.playing_risk import DEFAULT_DIRECTORY
from hearts.strategies.win7.API import Win7Strategy

from ..paths import HEARTS, RESULTS

ROOT = RESULTS / "e05_seed20261225"
LAYOUTS = ("WRRR", "WWRR", "WRWR", "RWWW")
PARAMETERS = dict(samples=256, incoming_samples=128, allocations_per_incoming=64)


def seats(layout, rotation):
    return layout[-rotation:] + layout[:-rotation]


def stream_seed(seed, block, *keys):
    return Random(":".join(map(str, ("E05", seed, block, *keys)))).getrandbits(64)


class PairedRubis:
    """Share only identical pass computations. Memory and play RNG are private."""

    def __init__(self, pass_seed, play_seed, cache):
        self.pass_seed = pass_seed
        self.cache = cache
        self.agent = RubisV1(seed=play_seed, **PARAMETERS)

    def choose_pass(self, obs):
        key = (obs.seat, obs.hand, obs.public.pass_direction, self.pass_seed)
        if key not in self.cache:
            self.cache[key] = self.agent.passing.choose_pass(obs, self.pass_seed)
        return self.cache[key]

    def choose_play(self, obs):
        # V1 initializes DealMemory from the actual pass history on first play.
        return self.agent.choose_play(obs)

    def choose_settlement(self, obs):
        return self.agent.choose_settlement(obs)


def make_agents(seed, block, number, layout, rotation, cache):
    return tuple(
        Win7Strategy() if kind == "W" else PairedRubis(
            stream_seed(seed, block, number, seat, "pass"),
            stream_seed(seed, block, number, seat, "play", rotation), cache)
        for seat, kind in enumerate(seats(layout, rotation))
    )


def record(history):
    public = history.public
    return {
        "number": public.deal_number, "seed": history.seed,
        "direction": public.pass_direction.value,
        "passes": [[CARD_INDEX[c] for c in p.cards] for p in history.passing],
        "tricks": [[t.leader, *[CARD_INDEX[p.card] for p in t.plays], t.winner]
                   for t in public.tricks],
        "scores": public.result.score_deltas, "moon": public.result.moon_shooter,
    }


def simulate(seed, block, fixed, path):
    rules = RuleSet.standard()
    game_seed = stream_seed(seed, block, "deck")
    decks = Random(game_seed)
    entries = [(layout, rotation) for layout in LAYOUTS for rotation in range(4)]
    games = {}
    histories = {key: [] for key in entries}
    number = 0
    while number < fixed or any(game.state.result is None for game in games.values()):
        number += 1
        deck = decks.getrandbits(64)
        cache = {}
        for key in entries:
            if number > fixed and games[key].state.result is not None:
                continue
            agents = make_agents(seed, block, number, *key, cache)
            if number == 1:
                games[key] = Game(agents, rules, game_seed)
            game = games[key]
            if game.state.result is None:
                for player, agent in zip(game.players, agents, strict=True):
                    player.strategy = agent
                game.play_deal()
                history = game.state.deal_history[-1]
            else:
                # Games can end early. Finish the pre-specified fixed sample anyway.
                players = tuple(Player(PlayerState(s), a) for s, a in enumerate(agents))
                deal = Deal(players, rules, deck, number)
                deal.run()
                history = deal.history
            if history.seed != deck:
                raise ValueError("unpaired deck")
            histories[key].append(record(history))
    rows = []
    for (layout, rotation), game in games.items():
        result = game.state.result
        rows.append(dict(layout=layout, rotation=rotation, seats=seats(layout, rotation),
                         length=result.deal_count, scores=result.final_scores,
                         ranks=result.rankings, winners=result.winners,
                         deals=histories[layout, rotation]))
    data = dict(block=block, game_seed=game_seed, matches=rows)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    tmp.replace(path)
    return block, sum(len(row["deals"]) for row in rows)


def config(seed, fixed, blocks):
    root = HEARTS
    files = [Path(__file__), *DEFAULT_DIRECTORY.glob("*_hand_risk.npz")]
    for directory in ("core", "strategies/rubis_v1", "strategies/win7"):
        files.extend((root / directory).glob("*.py"))
    return dict(seed=seed, fixed=fixed, blocks=blocks, layouts=LAYOUTS,
                rubis=PARAMETERS, win7=dict(human_offsets=[1, 2, 3]),
                python=platform.python_version(), numpy=np.__version__,
                rules=RuleSet.standard().to_dict(),
                sha256={p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(files)})


def run(output, seed, fixed, blocks, workers):
    if fixed < 4 or fixed % 4 or blocks < 1 or workers < 1:
        raise ValueError("use whole pass cycles, positive blocks and workers")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "config.json"
    content = json.dumps(config(seed, fixed, blocks), indent=2)
    if manifest.exists() and manifest.read_text(encoding="utf-8") != content:
        raise ValueError("configuration differs, choose another output directory")
    manifest.write_text(content, encoding="utf-8")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = []
        for block in range(1, blocks + 1):
            path = output / f"block_{block:04d}.json.gz"
            if not path.exists():
                tasks.append(pool.submit(simulate, seed, block, fixed, path))
        for i, future in enumerate(as_completed(tasks), 1):
            block, deals = future.result()
            print(f"{i}/{len(tasks)}  block {block}: {deals} deals  "
                  f"{perf_counter()-start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--fixed", type=int, default=12)
    parser.add_argument("--blocks", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.output, args.seed, args.fixed, args.blocks, args.workers)


if __name__ == "__main__":
    main()
