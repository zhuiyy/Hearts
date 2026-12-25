"""Build V1-compatible counts exclusively from frozen V1 trajectories."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..rubis_v1 import e01_report, passing_risk, playing_risk
from .train import PARAMS, fingerprint

TABLES = ("passing_hand_risk.npz", "playing_hand_risk.npz")
MIN_SUPPORT = 128


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def diagnostics(output, manifest, directory):
    # Disjoint complete deals for stability. Do not split individual actions
    # from the same deal between halves.
    halves = np.zeros((2, 52), dtype=float)
    half = manifest["deals"] // 2
    for part in manifest["chunks"]:
        with np.load(output / part["path"], allow_pickle=False) as archive:
            records = archive["records"]
        side = (part["start"] + np.arange(len(records)) // 52 > half).astype(int)
        points = records["won"] * (records["hearts"] + 13 * records["pig"])
        np.add.at(halves, (side, records["card"]), points)
    if not np.all(halves.sum(axis=1) == 26 * half):
        raise ValueError("incorrect total points per half")
    delta = np.abs(halves[0] - halves[1]) / half
    stats = dict(half_deals=half, card_penalty_mae=float(delta.mean()),
                 card_penalty_max_delta=float(delta.max()), max_delta_card_index=int(delta.argmax()))
    with np.load(directory / TABLES[0], allow_pickle=False) as archive:
        counts = archive["general"].sum(axis=-1)
        stats["passing_general_supported_fraction"] = float(counts[counts >= MIN_SUPPORT].sum() / counts.sum())
    with np.load(directory / TABLES[1], allow_pickle=False) as archive:
        for metric, levels in playing_risk.LEVELS.items():
            # C2 must already have been played at every post-action state.
            if not np.array_equal(archive[f"{metric}_0_keys"], np.arange(1, 52)):
                raise ValueError(f"missing {metric} card marginals, collect more deals")
            supported = []
            for level in range(len(levels)):
                counts = archive[f"{metric}_{level}_counts"]
                supported.append(int(counts[counts >= (MIN_SUPPORT if level else 1)].sum()))
            exclusive = np.array(supported) - np.array(supported[1:] + [0])
            stats[metric + "_fraction_by_level"] = (exclusive / supported[0]).tolist()
    return stats


def build(output):
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    if (config["hashes"] != fingerprint() or config["parameters"] != PARAMS
            or config["strategy"] != "4 x frozen Rubis V1"):
        raise ValueError("expected matching frozen V1 sources and tables")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    directory = output / f"summary_{manifest['deals']:09d}"
    directory.mkdir(exist_ok=True)
    counts = e01_report.aggregate(output, manifest)
    if not np.all(counts.sum(axis=(1, 2, 3, 4)) == manifest["deals"]):
        raise ValueError("missing card observations")
    np.savez_compressed(directory / "conditional_histograms.npz", counts=counts)
    passing_risk.build(output)
    playing_risk.build(output)
    # E01 metadata defaults to its million-deal support cutoff.
    for filename in TABLES:
        path = (directory / filename).with_suffix(".json")
        info = json.loads(path.read_text(encoding="utf-8"))
        info["min_samples"] = MIN_SUPPORT
        if "counts" in info:
            with np.load(directory / filename, allow_pickle=False) as archive:
                for metric, levels in info["counts"].items():
                    for level, stats in levels.items():
                        n = archive[f"{metric}_{level}_counts"]
                        stats["supported_keys"] = int((n >= (MIN_SUPPORT if level != "0" else 1)).sum())
        path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    report = dict(strategy=config["strategy"], parameters=PARAMS, seed=config["seed"],
                  deals=manifest["deals"], plays=manifest["plays"], observations=manifest["deals"] * 312,
                  min_samples=MIN_SUPPORT, sha256={name: digest(directory / name) for name in TABLES},
                  frozen_v1={k: v for k, v in config["hashes"].items() if "rubis_v1/" in k},
                  diagnostics=diagnostics(output, manifest, directory))
    (directory / "provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["diagnostics"], indent=2))
    return directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    build(parser.parse_args().experiment)
