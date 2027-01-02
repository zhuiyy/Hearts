"""Time the same balanced set of tables with different worker counts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
import os
from random import Random
from time import perf_counter, process_time

from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.strategies import strategy_factory


AGENTS = (
    "win7", "random", "rubis_v1", "rubis_v1_5", "rubis_v1_6",
    "anti_moon_rubis", "mad_rubis", "moon", "greedy_rubis",
)


def schedule(seed: int, rotations: int):
    # Each agent appears once in each slot. Rotate seeds with the agents.
    rng = Random(seed)
    blocks = [(rng.getrandbits(64), [rng.getrandbits(64) for _ in range(4)])
              for _ in AGENTS]
    for rotation in range(rotations):
        for index, (deal_seed, seeds) in enumerate(blocks):
            slots = [(AGENTS[(index + k) % 9], seeds[k]) for k in range(4)]
            seats = slots[-rotation:] + slots[:-rotation]
            yield index, rotation, index % 4 + 1, deal_seed, seats


def peak_rss_mib():
    if os.name != "nt":
        return None
    import ctypes as ct

    class Counters(ct.Structure):
        _fields_ = [("size", ct.c_ulong), ("faults", ct.c_ulong),
                    ("peak", ct.c_size_t), ("rest", ct.c_size_t * 7)]

    counters = Counters()
    if ct.windll.psapi.GetProcessMemoryInfo(
        ct.c_void_p(-1), ct.byref(counters), ct.sizeof(counters)
    ):
        return round(counters.peak / 2**20, 1)
    return None


def play(job):
    index, rotation, number, seed, seats = job
    start, cpu = perf_counter(), process_time()
    players = tuple(Player(PlayerState(i), strategy_factory(name)(seed=s))
                    for i, (name, s) in enumerate(seats))
    deal = Deal(players, RuleSet.standard(), seed, number)
    deal.run()
    record = json.dumps(asdict(deal.history), sort_keys=True).encode()
    return dict(table=index, rotation=rotation, pid=os.getpid(), digest=sha256(record).hexdigest(),
                elapsed=perf_counter() - start, cpu=process_time() - cpu, rss=peak_rss_mib())


def benchmark(workers: int, seed: int, rotations: int):
    jobs = list(schedule(seed, rotations))
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(play, job) for job in jobs]):
            row = future.result()
            rows.append(row)
            print(json.dumps(row), flush=True)
    elapsed = perf_counter() - start
    rows.sort(key=lambda r: (r["rotation"], r["table"]))
    digests = [sha256("".join(r["digest"] for r in rows[i:i + 9]).encode()).hexdigest()
               for i in range(0, len(rows), 9)]
    print(json.dumps(dict(seed=seed, workers=workers, used=len({r["pid"] for r in rows}),
                          seconds=elapsed, trials=len(rows), per_hour=len(rows) * 3600 / elapsed,
                          cores=sum(r["cpu"] for r in rows) / elapsed, digests=digests)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026122812)
    parser.add_argument("--rotations", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    benchmark(args.workers, args.seed, args.rotations)


if __name__ == "__main__":
    main()
