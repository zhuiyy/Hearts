"""Use isolated locks and a stub supervisor to test desktop handoff."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import desktop
from .collect import exclusive


class DesktopTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.monitor = self.root / "monitor"
        self.monitor.mkdir()
        (self.root / "progress.json").write_text('{"completed": 12}')
        self.state = self.monitor / "status.json"
        self.state.write_text('{"state": "running"}')

    def test_wait_for_both_locks(self):
        for owner in (self.root, self.monitor):
            with exclusive(owner):
                self.assertFalse(desktop.available(self.root))
            self.assertTrue(desktop.available(self.root))

    def test_single_handoff(self):
        with patch.object(desktop, "available", side_effect=[False, True]), \
                patch.object(desktop.time, "sleep") as sleep, \
                patch.object(desktop.watch, "supervise", return_value=0) as start:
            self.assertEqual(desktop.wait_for_run(self.root), 0)
            sleep.assert_called_once_with(desktop.watch.POLL)
            start.assert_called_once_with(self.root, desktop.watch.COMMAND)

    def test_block_or_error_stops_handoff(self):
        with patch.object(desktop.watch, "supervise") as start:
            for state in ("needs_attention", "exited", "blocked", "stalled"):
                self.state.write_text(json.dumps(dict(state=state)))
                self.assertEqual(desktop.wait_for_run(self.root), 1)
            self.state.write_text('{"state": "running"}')
            (self.monitor / "NO_RESTART").touch()
            self.assertEqual(desktop.wait_for_run(self.root), 1)
            start.assert_not_called()

    def test_duplicate_desktop(self):
        folder = self.monitor / "desktop"
        folder.mkdir()
        with exclusive(folder), self.assertRaises(OSError):
            desktop.wait_for_run(self.root)
