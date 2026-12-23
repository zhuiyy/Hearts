"""E03: collect unchanged Rubis V1 and Random trajectories in separate environments."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet, PassDirection
from hearts.strategies.random.API import RandomStrategy
from hearts.strategies.rubis_v1.API import RubisV1
from hearts.strategies.rubis_v1.e01 import RECORD_DTYPE, DealRecorder, validate_records
from hearts.strategies.rubis_v1.memory import CARD_INDEX, DealMemory
from hearts.strategies.rubis_v1.playing_risk import DEFAULT_DIRECTORY

ENVIRONMENTS = {"4v1": 4, "3v1_1random": 3, "2v1_2random": 2}
PARAMETERS = {"samples": 256, "incoming_samples": 128, "allocations_per_incoming": 64}
PASS_COLUMNS = ("hearts", "pig", "void", "anti_moon", "opening", "loss")
PLAY_COLUMNS = ("current_risk", "remaining_risk", "loss")
SCHEMA_VERSION = 1
ROOT = Path(__file__).parent / "results" / "e03_seed42"


def mask(cards):
    return sum(1 << CARD_INDEX[card] for card in cards)


def seeds(seed, number):
    rng = Random(f"E03:{seed}:{number}")
    deck = rng.getrandbits(64)
    strategy = tuple(rng.getrandbits(64) for _ in range(4))
    seats = list(range(4))
    rng.shuffle(seats)
    return deck, strategy, seats


class Recorder(DealRecorder):
    def __init__(self, arrays, index):
        super().__init__(arrays["records"][index])
        self.arrays = arrays
        self.deal = index

    def action(self, observation, card, memory, scores=()):
        i = self.index
        a = self.arrays
        a["legal"][self.deal, i] = mask(observation.legal_cards)
        a["possible_owners"][self.deal, i] = memory.possible_owners
        for score in scores:
            c = CARD_INDEX[score.card]
            a["play_scores"][self.deal, i, c] = [getattr(score, key) for key in PLAY_COLUMNS]
            a["trick_risks"][self.deal, i, c] = [
                [r.win_probability, r.hearts, r.pig] for r in score.trick_risks
            ]
        self.record(observation, card, memory)

    def passing(self, observation, scores):
        seat = observation.seat
        for i, score in enumerate(scores):
            self.arrays["pass_candidates"][self.deal, seat, i] = mask(score.cards)
            self.arrays["pass_scores"][self.deal, seat, i] = [
                getattr(score, key) for key in PASS_COLUMNS
            ]


class RecordingV1(RubisV1):
    def __init__(self, seed, recorder):
        super().__init__(seed, **PARAMETERS)
        self.recorder = recorder

    def choose_pass(self, observation):
        # Same reset, memory update, random draw and evaluation as frozen RubisV1.
        self.reset()
        self.memory.update(observation)
        scores = self.passing.evaluate(observation, self._rng.getrandbits(64))
        self.recorder.passing(observation, scores)
        return scores[0].cards

    def choose_play(self, observation):
        card = super().choose_play(observation)
        self.recorder.action(observation, card, self.memory, self.last_scores)
        return card


class RecordingRandom(RandomStrategy):
    def __init__(self, seed, recorder):
        super().__init__(seed)
        self.recorder = recorder
        self.memory = DealMemory()

    def choose_play(self, observation):
        self.memory.update(observation)
        card = super().choose_play(observation)
        self.recorder.action(observation, card, self.memory)
        return card


def allocate(count):
    return {
        "records": np.empty((count, 52), dtype=RECORD_DTYPE),
        "legal": np.zeros((count, 52), dtype=np.uint64),
        "possible_owners": np.zeros((count, 52, 52), dtype=np.uint8),
        "play_scores": np.full((count, 52, 52, len(PLAY_COLUMNS)), np.nan, dtype=np.float32),
        "trick_risks": np.full((count, 52, 52, 4, 3), np.nan, dtype=np.float32),
        "pass_scores": np.full((count, 4, 286, len(PASS_COLUMNS)), np.nan, dtype=np.float32),
        "pass_candidates": np.zeros((count, 4, 286), dtype=np.uint64),
        "pre_hand": np.zeros((count, 4), dtype=np.uint64),
        "post_hand": np.zeros((count, 4), dtype=np.uint64),
        "outgoing": np.zeros((count, 4), dtype=np.uint64),
        "incoming": np.zeros((count, 4), dtype=np.uint64),
        "is_v1": np.zeros((count, 4), dtype=bool),
        "direction": np.zeros(count, dtype=np.uint8),
        "deal_number": np.zeros(count, dtype=np.int64),
        "deck_seed": np.zeros(count, dtype=np.uint64),
        "strategy_seeds": np.zeros((count, 4), dtype=np.uint64),
        "raw_penalty": np.zeros((count, 4), dtype=np.int16),
        "score_delta": np.zeros((count, 4), dtype=np.int16),
        "moon_shooter": np.full(count, -1, dtype=np.int8),
    }


def simulate(arrays, index, number, seed, env):
    deck_seed, strategy_seeds, seats = seeds(seed, number)
    roles = arrays["is_v1"][index]
    roles[seats[:ENVIRONMENTS[env]]] = True
    arrays["deal_number"][index] = number
    arrays["deck_seed"][index] = deck_seed
    arrays["strategy_seeds"][index] = strategy_seeds
    recorder = Recorder(arrays, index)
    players = tuple(Player(PlayerState(s),
                           (RecordingV1 if roles[s] else RecordingRandom)(strategy_seeds[s], recorder))
                    for s in range(4))
    deal = Deal(players, RuleSet.standard(), deck_seed, number)
    deal.deal_cards()
    arrays["pre_hand"][index] = [mask(p.state.hand.snapshot()) for p in players]
    direction = deal.state.pass_direction
    arrays["direction"][index] = list(PassDirection).index(direction)
    if direction != PassDirection.HOLD:
        deal.pass_cards()
    arrays["post_hand"][index] = [mask(p.state.hand.snapshot()) for p in players]
    result = deal.run()
    recorder.label(deal)
    for record in deal.history.passing:
        arrays["outgoing"][index, record.sender] = mask(record.cards)
        arrays["incoming"][index, record.receiver] = mask(record.cards)
    arrays["score_delta"][index] = result.score_deltas
    arrays["moon_shooter"][index] = -1 if result.moon_shooter is None else result.moon_shooter
    for row in recorder.rows:
        if row["won"]:
            seat = row["X"][row["card"]] - 1
            arrays["raw_penalty"][index, seat] += int(row["hearts"]) + 13 * int(row["pig"])


def validate(arrays, env):
    count = len(arrays["records"])
    records = arrays["records"]
    validate_records(records.reshape(-1), count)
    if not np.all(arrays["is_v1"].sum(axis=1) == ENVIRONMENTS[env]):
        raise ValueError("wrong strategy composition")
    if not np.all(arrays["raw_penalty"].sum(axis=1) == 26):
        raise ValueError("wrong total raw penalty")
    if not np.all((arrays["legal"] >> records["card"].astype(np.uint64)) & 1):
        raise ValueError("selected action is not legal")
    full = (1 << 52) - 1
    for i in range(count):
        pre, post, out, inc = map(lambda key: list(map(int, arrays[key][i])),
                                  ("pre_hand", "post_hand", "outgoing", "incoming"))
        if sum(pre) != full or sum(post) != full or any(x.bit_count() != 13 for x in pre + post):
            raise ValueError("invalid hand partition")
        for s in range(4):
            if out[s] & ~pre[s] or inc[s] & pre[s] or ((pre[s] ^ out[s]) | inc[s]) != post[s]:
                raise ValueError("invalid exchange")
            direction = list(PassDirection)[int(arrays["direction"][i])]
            if out[s].bit_count() != (0 if direction == PassDirection.HOLD else 3):
                raise ValueError("invalid pass count")
            if out[s] != inc[direction.receiver(s)]:
                raise ValueError("sender/receiver mismatch")
            if arrays["is_v1"][i, s] and direction != PassDirection.HOLD:
                candidates = arrays["pass_candidates"][i, s]
                if len(set(map(int, candidates))) != 286 or int(candidates[0]) != out[s]:
                    raise ValueError("chosen pass does not match V1 scoring")
        played = [0] * 4
        for row in records[i]:
            played[int(row["X"][row["card"]]) - 1] |= 1 << int(row["card"])
        if played != post:
            raise ValueError("recorded actions do not reconstruct post-passing hands")
        shooter = int(arrays["moon_shooter"][i])
        if shooter != (-1 if max(arrays["raw_penalty"][i]) != 26 else int(np.argmax(arrays["raw_penalty"][i]))):
            raise ValueError("moon label mismatch")


def simulate_chunk(env, seed, start, count, path):
    before = perf_counter()
    arrays = allocate(count)
    for i in range(count):
        simulate(arrays, i, start + i, seed, env)
    validate(arrays, env)
    path = Path(path)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **arrays)
    tmp.replace(path)
    return env, start, count, perf_counter() - before


def config(seed, chunk_size):
    source = Path(__file__).parents[1] / "rubis_v1"
    files = sorted(source.glob("*.py")) + [
        DEFAULT_DIRECTORY / "passing_hand_risk.npz",
        DEFAULT_DIRECTORY / "playing_hand_risk.npz",
    ]
    return {
        "schema": SCHEMA_VERSION, "seed": seed, "chunk_size": chunk_size,
        "parameters": PARAMETERS, "environments": ENVIRONMENTS,
        "rules": RuleSet.standard().to_dict(),
        "v1_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "pass_columns": PASS_COLUMNS, "play_columns": PLAY_COLUMNS,
        "trick_risk_columns": ["win_probability", "hearts", "pig"],
        "direction_encoding": [d.value for d in PassDirection],
        "allocation": "nested randomized strategy seats, identical deck and strategy seeds across environments",
    }


def run(output, deals, seed, chunk_size, workers):
    if min(deals, chunk_size, workers) <= 0 or deals % chunk_size:
        raise ValueError("positive counts required; deals must be divisible by chunk size")
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(json.dumps(config(seed, chunk_size)))
    cfg_path = output / "config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf-8")) != cfg:
        raise ValueError("incompatible experiment configuration")
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tasks = []
    done = 0
    for start in range(1, deals+1, chunk_size):
        for env in ENVIRONMENTS:
            folder = output / env / "data"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{start:09d}-{start+chunk_size-1:09d}.npz"
            if path.exists():
                done += chunk_size
            else:
                tasks.append((env, seed, start, chunk_size, str(path)))
    began = perf_counter()
    total = deals * len(ENVIRONMENTS)
    print(f"E03: {done}/{total} deals already available; {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(simulate_chunk, *task) for task in tasks]
        for future in as_completed(futures):
            env, start, n, elapsed = future.result()
            done += n
            print(f"{done}/{total}: {env} {start}-{start+n-1} ({elapsed:.1f}s worker time)", flush=True)
    manifest = {"deals_per_environment": deals, "total_deals": total,
                "elapsed_seconds": perf_counter()-began, "schema": SCHEMA_VERSION}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--deals", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = parser.parse_args()
    run(a.output, a.deals, a.seed, a.chunk_size, a.workers)


if __name__ == "__main__":
    main()
