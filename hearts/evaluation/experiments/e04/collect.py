"""E04: estimate a symmetric four-player policy game from independent Deals."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from itertools import combinations_with_replacement
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.strategies.rubis_v1.playing_risk import DEFAULT_DIRECTORY

from ..paths import HEARTS, RESULTS
from .legacy.mad_rubis_v1.API import DEFAULT_THETA

POOL = ("random", "rubis_v1", "moon", "mad_rubis_v1",
        "greedy_rubis_v1", "anti_moon_rubis")
V1_PARAMETERS = {"samples": 256, "incoming_samples": 128, "allocations_per_incoming": 64}
PARAMETERS = {
    "random": {},
    "rubis_v1": V1_PARAMETERS,
    "moon": V1_PARAMETERS,
    "mad_rubis_v1": {**V1_PARAMETERS, "theta": DEFAULT_THETA},
    "greedy_rubis_v1": V1_PARAMETERS,
    "anti_moon_rubis": V1_PARAMETERS,
}
ROOT = RESULTS / "e04_pool_seed42"


def profiles(size):
    return tuple(combinations_with_replacement(range(size), 4))


def profile_name(profile):
    return "-".join(map(str, profile))


def relative_payoff(scores):
    scores = np.asarray(scores, dtype=float)
    return (scores.sum(axis=-1, keepdims=True) - 4.0 * scores) / 3.0


def seeds(seed, number):
    rng = Random(f"E04:{seed}:{number}")
    deck_seed = rng.getrandbits(64)
    strategy_seeds = tuple(rng.getrandbits(64) for _ in range(4))
    order = list(range(4))
    rng.shuffle(order)
    return deck_seed, strategy_seeds, order


def simulate_deal(profile, pool, parameters, seed, number):
    deck_seed, strategy_seeds, order = seeds(seed, number)
    seats = tuple(profile[slot] for slot in order)
    strategies = []
    for strategy_id, strategy_seed in zip(seats, strategy_seeds, strict=True):
        name = pool[strategy_id]
        package = "hearts.strategies" if name in {"rubis_v1", "random"} else f"{__package__}.legacy"
        factory = import_module(f"{package}.{name}.API").create_strategy
        strategies.append(factory(seed=strategy_seed, **parameters[name]))
    players = tuple(Player(PlayerState(seat), strategy)
                    for seat, strategy in enumerate(strategies))
    result = Deal(players, RuleSet.standard(), deck_seed, number).run()
    shooter = -1 if result.moon_shooter is None else result.moon_shooter
    return number, deck_seed, strategy_seeds, seats, result.score_deltas, shooter


def validate(arrays, profile, start, count):
    shapes = {"numbers": (count,), "deck_seeds": (count,), "strategy_seeds": (count, 4),
              "strategies": (count, 4), "scores": (count, 4), "moon_shooters": (count,)}
    if any(arrays[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("invalid E04 chunk shape")
    if not np.array_equal(arrays["numbers"], np.arange(start, start + count)):
        raise ValueError("incorrect E04 deal numbers")
    if not np.all(np.sort(arrays["strategies"], axis=1) == profile):
        raise ValueError("incorrect E04 strategy composition")
    for scores, shooter in zip(arrays["scores"], arrays["moon_shooters"], strict=True):
        if shooter == -1:
            if scores.sum() != 26 or np.any(scores < 0) or np.max(scores) == 26:
                raise ValueError("invalid ordinary deal scores")
        elif not 0 <= shooter < 4 or not (
            (scores[shooter] == -26 and scores.sum() == -26 and np.count_nonzero(scores) == 1)
            or (scores[shooter] == 0 and np.count_nonzero(scores == 26) == 3)
        ):
            raise ValueError("invalid moon settlement")
    if not np.allclose(relative_payoff(arrays["scores"]).sum(axis=1), 0):
        raise ValueError("relative payoffs must be zero-sum")


def simulate_chunk(profile, pool, parameters, seed, start, count, path):
    rows = [simulate_deal(profile, pool, parameters, seed, number)
            for number in range(start, start + count)]
    numbers, deck, strategy_seeds, strategies, scores, shooters = zip(*rows, strict=True)
    arrays = {"numbers": np.array(numbers, dtype=np.int64),
              "deck_seeds": np.array(deck, dtype=np.uint64),
              "strategy_seeds": np.array(strategy_seeds, dtype=np.uint64),
              "strategies": np.array(strategies, dtype=np.int16),
              "scores": np.array(scores, dtype=np.int16),
              "moon_shooters": np.array(shooters, dtype=np.int8)}
    validate(arrays, profile, start, count)
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as file:
        np.savez_compressed(file, **arrays)
    temporary.replace(path)
    return count


def configuration(pool, parameters, seed, chunk_size):
    hearts = HEARTS
    strategies = hearts / "strategies"
    files = set((hearts / "core").glob("*.py"))
    for name in {*pool, "rubis_v1"}:
        root = strategies if name in {"rubis_v1", "random"} else Path(__file__).parent / "legacy"
        files.update((root / name).glob("*.py"))
    files.update((DEFAULT_DIRECTORY / "passing_hand_risk.npz",
                  DEFAULT_DIRECTORY / "playing_hand_risk.npz", Path(__file__)))
    return {
        "schema": 1,
        "pool": list(pool),
        "parameters": parameters,
        "seed": seed,
        "chunk_size": chunk_size,
        "rules": RuleSet.standard().to_dict(),
        "payoff": "(sum(score_deltas)-4*own_score_delta)/3",
        "seat_sampling": "independent uniform shuffle conditional on profile",
        "paired_seeds": "identical deck and seat strategy seeds for equal deal numbers",
        "sha256": {str(path.relative_to(hearts)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(files)},
    }


def chunk_path(output, profile, start):
    return output / "profiles" / profile_name(profile) / f"chunk_{start:08d}.npz"


def run(output, pool, deals, seed, chunk_size, workers):
    if not pool or len(set(pool)) != len(pool) or any(name not in PARAMETERS for name in pool):
        raise ValueError("pool must contain distinct supported strategies")
    if deals <= 0 or chunk_size <= 0 or deals % chunk_size or workers <= 0:
        raise ValueError("deals must be a positive multiple of chunk-size; workers must be positive")
    output.mkdir(parents=True, exist_ok=True)
    parameters = {name: PARAMETERS[name] for name in pool}
    config_path = output / "config.json"
    # Round-trip enums and tuples before comparing with a previously saved JSON.
    config = json.loads(json.dumps(configuration(pool, parameters, seed, chunk_size)))
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("existing E04 configuration differs; choose another output directory")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    combinations = profiles(len(pool))
    tasks = []
    completed = 0
    for profile in combinations:
        for start in range(1, deals + 1, chunk_size):
            path = chunk_path(output, profile, start)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                with np.load(path) as arrays:
                    validate(arrays, profile, start, chunk_size)
                completed += chunk_size
            else:
                tasks.append((profile, start, path))
    total = len(combinations) * deals
    print(f"E04: {len(combinations)} profiles, {total} Deals; {completed} already complete", flush=True)
    before = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(simulate_chunk, profile, pool, parameters, seed,
                                   start, chunk_size, path) for profile, start, path in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            completed += future.result()
            if index % 12 == 0 or completed == total:
                print(f"  {completed}/{total} Deals ({completed / total:.1%})", flush=True)
    manifest = {"profiles": len(combinations), "deals_per_profile": deals,
                "total_deals": total, "elapsed_seconds": perf_counter() - before}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", nargs="+", choices=POOL, default=POOL)
    parser.add_argument("--deals", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.output, tuple(args.pool), args.deals, args.seed, args.chunk_size, args.workers)


if __name__ == "__main__":
    main()
