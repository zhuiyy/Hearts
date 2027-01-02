"""Run four automatic E07 stages, resuming only a verified matching snapshot."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import time

from ..paths import RESULTS
from .analysis import report, summarize
from .records import atomic, config, encode, play, restore, save
from .schedule import schedule


@contextmanager
def exclusive(root):
    with (root / "run.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def prepare(root, snapshot):
    path = root / "config.json"
    if path.exists():
        if path.read_text(encoding="utf-8").strip() != encode(snapshot):
            raise ValueError("configuration or source mismatch, refuse to resume")
    elif any(p.name != "run.lock" for p in root.iterdir()):
        raise ValueError("refuse to reuse nonempty directory without configuration")
    else:
        atomic(path, encode(snapshot))


def run(root, seed, pilot, workers):
    stages = schedule(seed, pilot)
    snapshot = config(seed, pilot, stages)
    prepare(root, snapshot)
    records = root / "records"
    records.mkdir(exist_ok=True)
    total = sum(map(len, stages))
    expected = {j.key for stage in stages for j in stage}
    if any(p.stem not in expected for p in records.glob("*.json")):
        raise ValueError("unexpected checkpoint")
    status = root / "progress.json"
    prior = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
    elapsed = prior.get("elapsed", 0)
    rows = []
    previous = []
    started = time.monotonic()
    next_log = started + 600

    def snapshot_status(stage, state):
        seconds = elapsed + time.monotonic() - started
        rate = 3600 * len(rows) / seconds
        return dict(stage=stage, state=state, completed=len(rows), total=total, updated=now(),
                    workers=workers, elapsed=seconds, rate=rate, pid=os.getpid(),
                    hours_left=(total - len(rows)) / rate if rate else None)

    def update(stage, state, announce=False):
        info = snapshot_status(stage, state)
        atomic(status, encode(info))
        if announce:
            print(encode(info), flush=True)
            with (root / "events.jsonl").open("a", encoding="utf-8", newline="\n") as log:
                log.write(encode(info) + "\n")
        return info

    cached = {}
    for stage in stages:
        for job in stage:
            path = records / f"{job.key}.json"
            if path.exists():
                cached[job.key] = restore(path, job)
    print(f"{now()} verified {len(cached)}/{total} records in {root}", flush=True)
    if len(cached) == total and prior.get("state") == "complete" and all(
        (root / f"stage_{i}.{ext}").exists() for i in range(1, 5) for ext in ("json", "md")
    ):
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for number, jobs in enumerate(stages, 1):
            pending = []
            for job in jobs:
                if job.key in cached:
                    rows.append((job, cached[job.key]))
                else:
                    pending.append(job)
            base = root / f"stage_{number}"
            if not pending and all(base.with_suffix(s).exists() for s in (".md", ".json")):
                summary = summarize(rows)
                previous = summary["order"]
                continue
            update(number, "running", True)
            futures = {pool.submit(play, job): job for job in pending}
            for future in as_completed(futures):
                job = futures[future]
                result = save(records / f"{job.key}.json", job, future.result())
                rows.append((job, result))
                announce = time.monotonic() >= next_log
                update(number, "running", announce)
                if announce:
                    next_log = time.monotonic() + 600
            if snapshot != config(seed, pilot, stages):
                raise RuntimeError("source or table changed during collection")
            summary = summarize(rows)
            if not pilot:
                if (any(x["score"]["n"] != number * 336 for x in summary["agents"].values())
                        or any(x["n"] != number * 126 for v in summary["matrix"].values()
                               for x in v.values())):
                    raise RuntimeError("unbalanced samples")
            info = snapshot_status(number, "reported")
            text = report(summary, number, previous, info, pilot)
            atomic(base.with_suffix(".json"), encode(summary))
            atomic(base.with_suffix(".md"), text)
            previous = summary["order"]
            update(number, "reported", True)
    update(4, "complete", True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (2026122815 if args.pilot else 2026122814)
    label = "e07_pilot" if args.pilot else "e07"
    root = args.output or RESULTS / f"{label}_seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root):
        for attempt in range(3):
            try:
                run(root, seed, args.pilot, args.workers)
                break
            except BrokenProcessPool:
                if attempt == 2:
                    raise
                with (root / "events.jsonl").open("a", encoding="utf-8", newline="\n") as log:
                    log.write(encode(dict(updated=now(), state="pool_retry", retry=attempt+1)) + "\n")
                time.sleep(5)


if __name__ == "__main__":
    main()
