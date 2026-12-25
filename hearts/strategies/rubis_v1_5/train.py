"""Independent four-seat frozen V1 deals with restartable E01-format chunks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from ..rubis_v1 import e01
from ..rubis_v1.API import RubisV1
from ..rubis_v1.playing_risk import DEFAULT_DIRECTORY
from .passing import FastPassing

ROOT = Path(__file__).parent
PARAMS = dict(samples=256, incoming_samples=128, allocations_per_incoming=64)


class RecordingV1(RubisV1):
    def __init__(self, seed, recorder, fast=True):
        super().__init__(seed=seed, **PARAMS)
        if fast:
            self.passing = FastPassing(self.passing.risk, incoming_samples=PARAMS["incoming_samples"],
                                       allocations_per_incoming=PARAMS["allocations_per_incoming"])
        self.recorder = recorder

    def choose_play(self, observation):
        card = super().choose_play(observation)
        self.recorder.record(observation, card, self.memory)
        return card


def simulate(seed, number, rows, fast=True):
    deck_seed, seeds = e01.seeds_for_deal(seed, number)
    recorder = e01.DealRecorder(rows)
    players = tuple(Player(PlayerState(i), RecordingV1(s, recorder, fast)) for i, s in enumerate(seeds))
    deal = Deal(players, RuleSet.standard(), deck_seed, number)
    deal.run()
    recorder.label(deal)
    return deal.history


def chunk(start, count, seed, path):
    rows = np.empty(count * 52, dtype=e01.RECORD_DTYPE)
    for i in range(count):
        simulate(seed, start+i, rows[i*52:(i+1)*52])
    e01.validate_records(rows, count)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, records=rows)
    tmp.replace(path)
    return count


def fingerprint():
    files = [ROOT / "passing.py", ROOT / "train.py", *DEFAULT_DIRECTORY.glob("*_hand_risk.npz")]
    for subdir in ("core", "strategies/rubis_v1"):
        files.extend((ROOT.parents[1] / subdir).glob("*.py"))
    return {p.relative_to(ROOT.parents[1]).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def collect(output, deals, workers, seed=42, chunk_size=16):
    if min(deals, workers, chunk_size) <= 0 or deals % 4:
        raise ValueError("use positive workers and chunk size, and complete four-deal cycles")
    (output / "data").mkdir(parents=True, exist_ok=True)
    config = e01.experiment_config(seed, chunk_size)
    config.update(strategy="4 x frozen Rubis V1", parameters=PARAMS, hashes=fingerprint(),
                  numpy=np.__version__, python=platform.python_version())
    marker = output / "config.json"
    content = json.dumps(config, indent=2)
    if marker.exists():
        if marker.read_text(encoding="utf-8") != content:
            raise ValueError("frozen V1/config changed, select a new output directory")
    else:
        if any((output / "data").glob("*.npz")):
            raise ValueError("missing configuration for existing chunks")
        marker.write_text(content, encoding="utf-8")

    started = perf_counter()
    chunks, jobs = [], []
    for start in range(1, deals+1, chunk_size):
        count = min(chunk_size, deals-start+1)
        rel = "data/" + e01.chunk_name(start, count)
        path = output / rel
        chunks.append(dict(start=start, deals=count, path=rel))
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                e01.validate_records(archive["records"], count)
        else:
            jobs.append((start, count, seed, path))
    existing = deals - sum(job[1] for job in jobs)
    print(f"Frozen V1: {existing}/{deals} cached, {workers} workers", flush=True)
    done = 0
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(chunk, *job) for job in jobs]
            for f in as_completed(futures):
                done += f.result()
                elapsed = perf_counter()-started
                print(f"{existing+done}/{deals} deals, {done/elapsed:.2f} deals/s, {elapsed:.1f}s", flush=True)
    if config["hashes"] != fingerprint():
        raise RuntimeError("source or tables changed during sampling")
    manifest = dict(deals=deals, plays=52*deals, chunks=chunks, cached=existing,
                    elapsed_seconds=perf_counter()-started)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "seed42")
    parser.add_argument("--deals", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    collect(args.output, args.deals, args.workers, args.seed, args.chunk_size)
    if not args.collect_only:
        from .tables import build
        build(args.output)


if __name__ == "__main__":
    main()
