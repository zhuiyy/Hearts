"""Supervise the existing E07 collector without changing its frozen snapshot."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ..paths import HEARTS, RESULTS
from .collect import exclusive, now
from .records import atomic, encode

ROOT = RESULTS / "e07_seed2026122814"
COMMAND = [sys.executable, "-B", "-u", "-m", f"{__package__}.collect", "--workers", "18"]
POLL = 10
STALE = 600


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _complete(root, progress):
    if progress.get("state") != "complete" or progress["completed"] != progress["total"]:
        return False
    if sum(1 for _ in (root / "records").glob("*.json")) != progress["total"]:
        return False
    for i in range(1, 5):
        summary = _read(root / f"stage_{i}.json")
        expected = i * progress["total"] // 4
        if (summary["trials"] != expected or summary["decks"] * 4 != expected
                or not (root / f"stage_{i}.md").stat().st_size):
            return False
    return True


def _retryable(code, log):
    if code & 0xffffffff in (0xc0000005, 0xc0000374, 0xc0000409):
        return True
    if code != 1:
        return False
    with log.open("rb") as handle:
        handle.seek(max(0, log.stat().st_size - 8192))
        tail = handle.read().rstrip().splitlines()
    if not tail:
        return False
    if tail[-1].startswith(b"concurrent.futures.process.BrokenProcessPool:"):
        return True

    # These two worker failures disappeared on replay of the frozen E07 jobs.
    # Match the final worker frame as well as the exception, never NameError alone.
    frames = {
        b"NameError: name 'reshape' is not defined": b'rubis_v1/passing.py", line 120, in _score',
        b"NameError: name 'broadcast_to' is not defined": b'rubis_v1/playing.py", line 101, in combine',
    }
    expected = frames.get(tail[-1])
    if not expected or tail.count(tail[-1]) != 2:
        return False
    worker = tail[:tail.index(tail[-1])]
    if not any(line.startswith(b"concurrent.futures.process._RemoteTraceback:") for line in worker):
        return False
    frame = next((line for line in reversed(worker) if line.startswith(b'  File "')), b"")
    return frame.replace(b"\\", b"/").endswith(b"/strategies/" + expected)


def supervise(root: Path, command: list[str]) -> int:
    """Resume an existing batch under one supervisor, with at most one retry."""
    if not (root / "config.json").is_file() or not (root / "records").is_dir():
        raise FileNotFoundError("expected an existing E07 batch")
    folder = root / "monitor"
    folder.mkdir(exist_ok=True)
    progress_path = root / "progress.json"
    status = folder / "status.json"
    pid = os.getpid()
    info = {"watch_pid": pid}

    def publish(state, event=True, **fields):
        row = dict(info, updated=now(), state=state, **fields)
        atomic(status, encode(row))
        if event:
            with (folder / "events.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(encode(row) + "\n")

    with exclusive(folder):
        try:
            prior = _read(progress_path)
            info.update(completed=prior["completed"], stage=prior["stage"])
            if prior["state"] == "complete":
                if not _complete(root, prior):
                    raise ValueError("incomplete output")
                publish("complete")
                return 0
            # The collector also takes this lock itself, covering the launch race.
            with exclusive(root):
                publish("resume", prior_pid=prior["pid"])
            for attempt in range(2):
                if (folder / "NO_RESTART").exists():
                    publish("blocked")
                    return 1
                log = folder / f"collector-{time.time_ns()}.log"
                with log.open("xb") as stream:
                    child = subprocess.Popen(
                        command, cwd=HEARTS.parent, stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT,
                        env=dict(os.environ, PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1"),
                    )
                info.update(collector_pid=child.pid, attempt=attempt, log=log.name)
                publish("starting")
                started = time.monotonic()
                last = "starting"
                while True:
                    try:
                        code = child.wait(timeout=POLL)
                    except subprocess.TimeoutExpired:
                        code = None
                    progress = _read(progress_path)
                    owned = progress["pid"] == child.pid
                    if owned:
                        info.update(completed=progress["completed"], stage=progress["stage"],
                                    progress_updated=progress["updated"])
                    if code is not None:
                        break
                    age = (time.time() - progress_path.stat().st_mtime if owned
                           else time.monotonic() - started)
                    state = "running" if owned else "starting"
                    if age > STALE:
                        state = "stalled"
                    publish(state, event=state != last, age_seconds=round(age))
                    last = state
                if code == 0 and owned and _complete(root, progress):
                    publish("complete")
                    return 0
                publish("exited", exit_code=code)
                if attempt or not _retryable(code, log):
                    publish("needs_attention", exit_code=code)
                    return 1
                publish("retry_pending", exit_code=code)
                time.sleep(30)
        except Exception as error:
            publish("needs_attention", error=repr(error))
            raise


if __name__ == "__main__":
    sys.exit(supervise(ROOT, COMMAND))
