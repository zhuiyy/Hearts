"""Exercise the monitor with isolated child processes and no formal records."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import watch


class WatchTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "records").mkdir()
        (self.root / "config.json").write_text("{}")
        (self.root / "progress.json").write_text(json.dumps(
            dict(pid=0, stage=1, state="running", completed=0, total=16)
        ))
        self.folder = self.root / "monitor"

    def events(self):
        return [json.loads(line)["state"] for line in
                (self.folder / "events.jsonl").read_text().splitlines()]

    def child(self, script):
        return watch.supervise(self.root, [sys.executable, "-B", "-c", script])

    def test_stalled_and_validation_failure(self):
        with patch.object(watch, "POLL", 0.02), patch.object(watch, "STALE", 0.01):
            self.assertEqual(self.child("import time; time.sleep(.2); raise ValueError()"), 1)
        self.assertEqual(self.events(), ["resume", "starting", "stalled", "exited",
                                         "needs_attention"])

    def test_retry_limit(self):
        with patch.object(watch.time, "sleep") as wait:
            self.assertEqual(self.child(
                "from concurrent.futures.process import BrokenProcessPool; "
                "raise BrokenProcessPool('test')"
            ), 1)
            wait.assert_called_once_with(30)
        self.assertEqual(self.events().count("exited"), 2)
        self.assertEqual(self.events().count("retry_pending"), 1)
        self.assertEqual(self.events()[-1], "needs_attention")

    def test_exit_without_reports_is_not_success(self):
        self.assertEqual(self.child("pass"), 1)
        self.assertEqual(self.events()[-1], "needs_attention")

    def test_operator_block_and_single_owner(self):
        self.folder.mkdir()
        (self.folder / "NO_RESTART").touch()
        with watch.exclusive(self.folder):
            with self.assertRaises(OSError):
                self.child("pass")
        self.assertEqual(self.child("pass"), 1)
        self.assertEqual(self.events(), ["resume", "blocked"])

    def test_windows_crash_vs_interrupt(self):
        self.assertTrue(watch._retryable(0xC0000005, None))
        self.assertFalse(watch._retryable(0xC000013A, None))

    def test_observed_worker_errors_require_exact_frame_and_final_error(self):
        log = self.root / "collector.log"
        for name, frame in (("reshape", "passing.py\", line 120, in _score"),
                            ("broadcast_to", "playing.py\", line 101, in combine")):
            error = f"NameError: name '{name}' is not defined"
            text = (f'concurrent.futures.process._RemoteTraceback: \n'
                    f'  File "D:\\hearts\\strategies\\rubis_v1\\{frame}\n{error}\n'
                    f'Traceback (most recent call last):\n{error}\n')
            log.write_text(text)
            self.assertTrue(watch._retryable(1, log))
            for negative in (error, text.replace(name, "other"), text.replace(frame, "other"),
                             text + "ValueError: inconsistent history", text.splitlines()[1]):
                log.write_text(negative)
                self.assertFalse(watch._retryable(1, log))
