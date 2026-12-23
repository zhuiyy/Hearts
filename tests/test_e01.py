import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless


@skipUnless(importlib.util.find_spec("numpy") is not None, "E01 requires the research extra")
class E01Tests(TestCase):
    def test_exact_location_and_action_multiplicities(self):
        import numpy as np

        from hearts.strategies.rubis_v1.e01_multiplicity import multiplicity_counts, pack_records

        states = np.zeros((6, 52), dtype=np.int8)
        states[3:5, 10] = -4
        states[5, 10] = 4
        packed = pack_records(states, np.array([1, 1, 2, 3, 3, 1], dtype=np.uint8))
        x, cx = multiplicity_counts(packed)
        self.assertEqual(dict(x), {1: 1, 2: 1, 3: 1})
        self.assertEqual(dict(cx), {1: 2, 2: 2})

    def test_recording_does_not_change_random_actions(self):
        import numpy as np

        from hearts.core.deal import Deal
        from hearts.core.player import Player, PlayerState
        from hearts.core.rules import RuleSet
        from hearts.strategies.random.API import create_strategy
        from hearts.strategies.rubis_v1.e01 import RECORD_DTYPE, seeds_for_deal, simulate_deal, validate_records
        from hearts.strategies.rubis_v1.memory import CARD_INDEX

        rules = RuleSet.standard()
        rows = np.empty(4 * 52, dtype=RECORD_DTYPE)
        for number in range(1, 5):
            recorded = rows[(number - 1) * 52:number * 52]
            simulate_deal(91, number, rules, recorded)
            seed, seeds = seeds_for_deal(91, number)
            players = tuple(Player(PlayerState(seat), create_strategy(value)) for seat, value in enumerate(seeds))
            reference = Deal(players, rules, seed, number)
            reference.run()
            cards = [CARD_INDEX[play.card] for trick in reference.history.public.tricks for play in trick.plays]
            self.assertEqual(recorded["card"].tolist(), cards)
        validate_records(rows, 4)

    def test_query_and_report_use_identical_sample_counts(self):
        import numpy as np

        from hearts.strategies.rubis_v1.e01 import chunk_name, experiment_config, simulate_chunk
        from hearts.strategies.rubis_v1.e01_query import query
        from hearts.strategies.rubis_v1.e01_report import summarize

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            path = root / "data" / chunk_name(1, 5)
            simulate_chunk(1, 5, 42, str(path))
            manifest = {"deals": 5, "plays": 260, "chunks": [{"deals": 5, "path": f"data/{path.name}"}]}
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (root / "config.json").write_text(json.dumps(experiment_config(42, 5)), encoding="utf-8")
            directory = summarize(root, manifest)
            self.assertTrue((directory / "report.html").is_file())
            result = query(root, "C2")
            self.assertEqual(result["plays"], 5)
            with np.load(path, allow_pickle=False) as archive:
                records = archive["records"]
                state = tuple(map(int, records[0]["X"]))
                self.assertEqual(result["p_win"], float(records["won"][records["card"] == 0].mean()))
            exact = query(root, "C2", exact_state=state)
            self.assertGreaterEqual(exact["plays"], 1)
