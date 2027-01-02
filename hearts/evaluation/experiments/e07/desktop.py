"""Take over an interrupted E07 run from a long-lived local terminal."""

import json
import os
from pathlib import Path
import time

from . import watch
from .collect import exclusive, now
from .records import atomic, encode


def available(root: Path) -> bool:
    try:
        with exclusive(root / "monitor"), exclusive(root):
            return True
    except (BlockingIOError, PermissionError):
        return False


def wait_for_run(root: Path) -> int:
    monitor = root / "monitor"
    folder = monitor / "desktop"
    folder.mkdir(exist_ok=True)

    def status(state: str, completed: int) -> None:
        data = dict(updated=now(), pid=os.getpid(), state=state, completed=completed)
        atomic(folder / "status.json", encode(data))
        print(f"{data['updated']}  E07  {completed} games  {state}", flush=True)

    with exclusive(folder):
        while True:
            progress = json.loads((root / "progress.json").read_bytes())
            count = progress["completed"]
            if (monitor / "NO_RESTART").exists():
                status("blocked", count)
                return 1
            if not available(root):
                status("waiting", count)
                time.sleep(watch.POLL)
                continue

            # Do not turn an explicit failure into an automatic retry.
            previous = json.loads((monitor / "status.json").read_bytes())
            if previous["state"] not in {"running", "starting", "resume", "complete"}:
                status("needs_attention", count)
                return 1
            status("handoff", count)
            break

        # supervise re-acquires both locks and validates the existing batch.
        code = watch.supervise(root, watch.COMMAND)
        count = json.loads((root / "progress.json").read_bytes())["completed"]
        status("complete" if code == 0 else "needs_attention", count)
        return code


if __name__ == "__main__":
    raise SystemExit(wait_for_run(watch.ROOT))
