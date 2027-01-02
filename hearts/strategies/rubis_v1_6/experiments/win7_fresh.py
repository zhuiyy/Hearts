"""Run the independent V1.6 A vs Win7 panel with the original tournament settings."""

import argparse
import json
from pathlib import Path

from .. import analysis, tournament as panel

SEED = 20261227
ROOT = panel.ROOT.parent / f"win7_{SEED}"
OUTPUT = panel.HERE / "data" / ROOT.name


def configure() -> None:
    # Keep both the play streams and the inherited configuration on the new seed.
    panel.SEED = panel.previous.SEED = analysis.SEED = SEED
    # The local V1.5 and own-heart controls do not share these decks.
    analysis.previous_rows = lambda *_: []
    analysis.baseline_available = lambda **_: False


def check_decks() -> None:
    decks = {panel.deck_seed(b, n) for b in range(1, 5) for n in range(1, 13)}
    old = json.loads((panel.ROOT / "config.json").read_text(encoding="utf-8"))
    if not panel.matches_panel({**old, "seed": SEED}):
        raise ValueError("unexpected strategy snapshot")
    if len(decks) != 48 or any(
        panel.read(p)["seed"] in decks for p in (panel.ROOT / "win7").glob("*.json.gz")
    ):
        raise ValueError("reused deal")


def pilot(path: Path) -> None:
    (path / "win7").mkdir(parents=True, exist_ok=False)
    (path / "config.json").write_text(json.dumps(panel.config(), indent=2), encoding="utf-8")
    for n, layout, rot in ((1, "RWWW", 0), (4, "WWRR", 1)):
        panel.chunk((path, "win7", 1, n, [layout], rot, False))
        row = panel.read(panel.path_for(path, "win7", 1, n, layout, rot))
        analysis.verify(row, "win7", panel.e05.seats(layout, rot), 1, n)
        print(n, row["seed"], row["scores"], flush=True)


if __name__ in ("__main__", "__mp_main__"):
    configure()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    check_decks()
    if args.pilot is not None:
        pilot(args.pilot)
    else:
        if not args.audit:
            panel.run(ROOT, ["win7"], 4, args.workers, archive=False)
        analysis.run(ROOT, 4, ["win7"], OUTPUT)
