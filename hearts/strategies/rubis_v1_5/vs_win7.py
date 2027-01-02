"""Match Rubis V1.5 against Win7 on the first blocks of the E05 deck panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from hearts.core.deal import Deal
from hearts.core.game import Game
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.evaluation.experiments.e05 import collect as e05
from ..win7.API import Win7Strategy
from .API import DEFAULT_DIRECTORY, RubisV15

ROOT = Path(__file__).parent / "results" / "vs_win7"
SEED = 20261225
FIXED = 12
PARAMETERS = dict(e05.PARAMETERS, rollouts=16)


class PairedV15(e05.PairedRubis):
    def __init__(self, pass_seed, play_seed):
        self.pass_seed = pass_seed
        self.cache = {}
        self.agent = RubisV15(seed=play_seed, **PARAMETERS)


def play_match(block, layout, rotation, path):
    game_seed = e05.stream_seed(SEED, block, "deck")
    decks = Random(game_seed)
    seats = e05.seats(layout, rotation)
    rules = RuleSet.standard()
    rows = []
    game = None
    while len(rows) < FIXED or game.state.result is None:
        number = len(rows) + 1
        deck = decks.getrandbits(64)
        agents = tuple(
            Win7Strategy() if kind == "W" else PairedV15(
                e05.stream_seed(SEED, block, number, seat, "pass"),
                e05.stream_seed(SEED, block, number, seat, "play", rotation))
            for seat, kind in enumerate(seats))
        if game is None:
            game = Game(agents, rules, game_seed)
        if game.state.result is None:
            for player, agent in zip(game.players, agents, strict=True):
                player.strategy = agent
            game.play_deal()
            history = game.state.deal_history[-1]
        else:
            # Complete the predeclared panel without changing match outcomes.
            players = tuple(Player(PlayerState(s), a) for s, a in enumerate(agents))
            deal = Deal(players, rules, deck, number)
            deal.run()
            history = deal.history
        if history.seed != deck:
            raise ValueError("unpaired deck")
        rows.append(e05.record(history))
    result = game.state.result
    match = dict(block=block, layout=layout, rotation=rotation, seats=seats,
                 length=result.deal_count, scores=result.final_scores, ranks=result.rankings,
                 winners=result.winners, deals=rows)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(match, separators=(",", ":")).encode(), mtime=0))
    tmp.replace(path)
    return len(rows)


def filename(root, block, layout, rotation):
    return root / f"{block:04d}_{layout}_{rotation}.json.gz"


def configuration():
    info = e05.config(SEED, FIXED, 1)
    del info["blocks"]
    info.update(rubis=PARAMETERS, strategy="rubis_v1_5")
    here = Path(__file__).parent
    files = [here / f for f in ("API.py", "playing.py", "passing.py", "vs_win7.py")]
    for path in [*files, *DEFAULT_DIRECTORY.glob("*.npz"), DEFAULT_DIRECTORY / "provenance.json"]:
        info["sha256"][path.relative_to(here.parents[1]).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return info


def run(root, blocks, workers):
    if blocks < 1 or workers < 1:
        raise ValueError("blocks and workers must be positive")
    root.mkdir(exist_ok=True, parents=True)
    config = json.dumps(configuration(), indent=2)
    marker = root / "config.json"
    if marker.exists() and marker.read_text(encoding="utf-8") != config:
        raise ValueError("configuration changed, use a fresh output directory")
    marker.write_text(config, encoding="utf-8")
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        # Start the longest (three V1.5 seats) matches first.
        for layout in e05.LAYOUTS:
            for block in range(1, blocks+1):
                for rotation in range(4):
                    path = filename(root, block, layout, rotation)
                    if not path.exists():
                        jobs.append(pool.submit(play_match, block, layout, rotation, path))
        print(f"{len(jobs)} pending matches, {workers} workers", flush=True)
        for i, future in enumerate(as_completed(jobs), 1):
            print(f"{i}/{len(jobs)}: {future.result()} deals, {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.output, args.blocks, args.workers)
