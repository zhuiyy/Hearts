"""Rubis V1.5: V1 self-play hand values and one trick of frozen V1 replies."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from ..rubis_v1.API import RubisV1
from ..rubis_v1.memory import DealMemory
from ..rubis_v1.passing_risk import PassingRiskTable
from ..rubis_v1.playing_risk import PlayingRiskTable
from .passing import FastPassing
from .playing import PlayingV15
from .tables import TABLES, digest

DEFAULT_DIRECTORY = Path(__file__).parent / "frozen"


@lru_cache(maxsize=4)
def _tables(directory):
    metadata = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    if metadata["strategy"] != "4 x frozen Rubis V1":
        raise ValueError("expected tables trained on Rubis V1 self-play")
    for name in TABLES:
        if digest(directory / name) != metadata["sha256"][name]:
            raise ValueError(f"inconsistent V1.5 snapshot: {name}")
    # Avoid silently switching teachers when the original policy changes.
    root = Path(__file__).resolve().parents[2]
    for name, expected in metadata["frozen_v1"].items():
        if Path(name).name not in {*TABLES, "API.py", "memory.py", "playing.py", "sampling.py",
                                   "playing_risk.py", "passing_risk.py", "passing.py"}:
            continue
        path = (root / name).resolve()
        if not path.is_relative_to(root / "strategies" / "rubis_v1"):
            raise ValueError("invalid teacher path")
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            if path.suffix != ".py" or sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected:
                raise ValueError(f"frozen V1 changed: {name}")
    minimum = metadata["min_samples"]
    return (PassingRiskTable(directory / TABLES[0], minimum),
            PlayingRiskTable(directory / TABLES[1], minimum))


class RubisV15(RubisV1):
    def __init__(self, seed=None, risk_directory=DEFAULT_DIRECTORY, samples=256, rollouts=16,
                 incoming_samples=128, allocations_per_incoming=64):
        self._rng = Random(seed)
        passing, playing = _tables(Path(risk_directory).resolve())
        self.passing = FastPassing(passing, incoming_samples=incoming_samples,
                                   allocations_per_incoming=allocations_per_incoming)
        self.playing = PlayingV15(playing, samples, rollouts)
        self.memory = DealMemory()
        self.last_scores = ()


def create_strategy(seed=None, **parameters):
    return RubisV15(seed=seed, **parameters)
