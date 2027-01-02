"""Cross-strategy experiment entry points, historical reads and collection boundaries."""

from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hearts.evaluation import experiments
from hearts.evaluation.experiments import archive, paths
from hearts.evaluation.experiments.e04 import collect as e04
from hearts.evaluation.experiments.e05 import collect as e05


class ExperimentPaths(unittest.TestCase):
    def test_experiment_entry_points(self):
        for name, extra in (("e03", ()), ("e04", ()), ("e05", ("cross", "diagnosis"))):
            for role in ("collect", "analysis", *extra):
                module = import_module(f"{experiments.__name__}.{name}.{role}")
                self.assertTrue(callable(module.main))

    def test_historical_data_paths(self):
        root = paths.HEARTS / "strategies" / "rubis_v2"
        self.assertEqual(paths.DATA, root / "data")
        self.assertEqual(paths.RESULTS, root / "results")
        for folder in ("e03_seed42", "e04_pool_seed42", "e05_seed20261225"):
            name = folder.split("_")[0]
            module = import_module(f"{experiments.__name__}.{name}.collect")
            self.assertEqual(module.ROOT, root / "results" / folder)

    def test_configs_fingerprint_implementations(self):
        for module, cfg in ((e04, e04.configuration(("random",), {"random": {}}, 7, 4)),
                            (e05, e05.config(7, 4, 1))):
            source = Path(module.__file__)
            hashes = {Path(k).as_posix(): v for k, v in cfg["sha256"].items()}
            key = source.relative_to(paths.HEARTS).as_posix()
            self.assertEqual(hashes[key], sha256(source.read_bytes()).hexdigest())


class ArchivedRuns(unittest.TestCase):
    def test_only_reviewed_pairs_with_identical_settings_are_readable(self):
        old = {"seed": 7, "sha256": {"old.py": "a"}}
        current = {"seed": 7, "sha256": {"new.py": "b"}}
        self.assertTrue(archive.matches_snapshot(current, current))
        self.assertFalse(archive.matches_snapshot(old, current))
        pair = {archive._fingerprint(old["sha256"]): archive._fingerprint(current["sha256"])}
        with patch.dict(archive._MIGRATIONS, pair):
            self.assertTrue(archive.matches_snapshot(old, current))
            self.assertFalse(archive.matches_snapshot(dict(old, seed=8), current))
            self.assertFalse(archive.matches_snapshot(dict(old, sha256={}), current))
            self.assertFalse(archive.matches_snapshot(old, dict(current, sha256={})))

    def test_moved_panel_requires_reviewed_sources_and_matching_settings(self):
        saved = {"seed": 1, "sha256": {"first": "a"}}
        current = {"seed": 1, "sha256": {"moved": "b"}}
        before = archive._fingerprint(saved["sha256"])
        after = archive._fingerprint(current["sha256"])
        with patch.dict(archive._PANEL_MOVES, {after: before}):
            self.assertTrue(archive.matches_snapshot(saved, current))
            self.assertFalse(archive.matches_snapshot(saved, dict(current, seed=2)))
            self.assertFalse(archive.matches_snapshot(saved, dict(current, sha256={"moved": "c"})))

    def test_read_compatibility_never_enables_resume(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "config.json"
            saved = dict(e05.config(7, 4, 1), sha256={"old.py": "a"})
            original = json.dumps(saved)
            marker.write_text(original, encoding="utf-8")
            current = json.loads(json.dumps(e05.config(7, 4, 1)))
            known = {archive._fingerprint(saved["sha256"]): archive._fingerprint(current["sha256"])}
            with patch.dict(archive._MIGRATIONS, known):
                self.assertTrue(archive.matches_snapshot(json.loads(original), current))
                with self.assertRaisesRegex(ValueError, "configuration differs"):
                    e05.run(root, 7, 4, 1, 1)
            self.assertEqual(marker.read_text(encoding="utf-8"), original)
