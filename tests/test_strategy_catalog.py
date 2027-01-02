"""Check the public entry points with just the resources shipped for play."""

import json
import re
import unittest
from importlib.util import find_spec
from pathlib import Path

from hearts.strategies import STRATEGY_LABELS, TABLE_FREE_STRATEGIES, strategy_factory
from hearts.web.session import catalog

ROOT = Path(__file__).resolve().parents[1]


class StrategyCatalogTests(unittest.TestCase):
    def test_catalog_matches_cli_and_web(self):
        guide = (ROOT / "docs/Usage.zh-CN.md").read_text(encoding="utf-8")
        table = guide.split("## 策略对照", 1)[1].split("\n## ", 1)[0]
        entries = re.findall(r"^\| \[`([a-z0-9_]+)`\]\(", table, re.MULTILINE)
        self.assertCountEqual(entries, STRATEGY_LABELS.keys())
        self.assertCountEqual((item["id"] for item in catalog()), ["human", *STRATEGY_LABELS])

    @unittest.skipUnless(find_spec("numpy"), "Rubis variants require NumPy")
    def test_only_current_versions_of_upgraded_variants_are_selectable(self):
        from hearts.strategies.rubis_v1_6.API import RubisV16

        for name, label in (("mad_rubis", "Mad Rubis"), ("greedy_rubis", "Greedy Rubis"),
                            ("anti_moon_rubis", "Anti-Moon Rubis"), ("moon", "Moon"),
                            ("cypher", "Cypher")):
            with self.subTest(name=name):
                self.assertEqual(STRATEGY_LABELS[name], label)
                factory = strategy_factory(name)
                self.assertEqual(factory.__module__, f"hearts.strategies.{name}.API")
                self.assertIsInstance(factory(seed=42), RubisV16)
        for old in ("mad_rubis_v1", "greedy_rubis_v1", "rubis_v2", "mad_rubis_v1_6",
                    "greedy_rubis_v1_6", "anti_moon_rubis_v1_6", "moon_v1_6"):
            with self.subTest(old=old), self.assertRaises(ValueError):
                strategy_factory(old)

    def test_create_registered_strategies(self):
        available = {item["id"] for item in catalog() if item["available"]}
        for name in STRATEGY_LABELS:
            if name not in TABLE_FREE_STRATEGIES and find_spec("numpy") is None:
                continue
            with self.subTest(strategy=name):
                self.assertIn(name, available)
                bot = strategy_factory(name)(seed=42)
                for method in ("choose_pass", "choose_play", "choose_settlement"):
                    self.assertTrue(callable(getattr(bot, method)))

    @unittest.skipUnless(find_spec("numpy"), "published Rubis strategies require NumPy")
    def test_external_roster(self):
        manifest = json.loads((ROOT / "integration/strategies.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 1)
        # Updating what external games can offer is a deliberate release decision.
        self.assertCountEqual(
            (item["id"] for item in manifest["strategies"]), ["rubis_v1_5", "rubis_v1_6"]
        )
        for item in manifest["strategies"]:
            with self.subTest(strategy=item["id"]):
                factory = strategy_factory(item["id"])
                self.assertEqual(
                    (factory.__module__, factory.__name__), (item["module"], item["factory"])
                )
                bot = factory(seed=42)
                for method in manifest["interface"]["methods"].values():
                    self.assertTrue(callable(getattr(bot, method)))
