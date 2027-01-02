"""Keep historical local data in place when moving the experiment code."""

from pathlib import Path

HEARTS = Path(__file__).resolve().parents[2]
STRATEGIES = HEARTS / "strategies"
# Only local records live here. No strategy is loaded from this directory.
_ARCHIVE = STRATEGIES / "rubis_v2"
RESULTS = _ARCHIVE / "results"
DATA = _ARCHIVE / "data"
