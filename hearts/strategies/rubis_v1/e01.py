"""E01: collect random-play events with exact visible card-location vectors."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from hearts.core.card import Card, Suit, QUEEN_OF_SPADES
from hearts.core.deal import Deal
from hearts.core.observation import PrivateObservation
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet
from hearts.strategies.random.API import RandomStrategy

from .memory import CARDS, CARD_INDEX, SUIT_INDEX, DealMemory


SCHEMA_VERSION = 1
Q_INDEX = CARD_INDEX[QUEEN_OF_SPADES]
IMPOSSIBLE, CERTAIN, UNKNOWN = 0, 1, 2
PRIOR_NAMES = ("impossible", "certain", "uncertain")
RECORD_DTYPE = np.dtype([
    ("card", "u1"),
    ("X", "i1", (52,)),
    ("trick", "u1"),
    ("win_prior", "u1"),
    ("pig_prior", "u1"),
    ("won", "u1"),
    ("hearts", "u1"),
    ("pig", "u1"),
])


def rule_priors(observation: PrivateObservation, card: Card, memory: DealMemory) -> tuple[int, int]:
    trick = observation.public.tricks[-1]
    lead = trick.lead_suit or card.suit
    future = sum(1 << ((trick.leader + offset) % 4) for offset in range(len(trick.plays) + 1, 4))
    if card.suit != lead or any(play.card.suit == lead and play.card.rank > card.rank for play in trick.plays):
        win_prior = IMPOSSIBLE
    else:
        first_higher = CARD_INDEX[card] + 1
        suit_end = (SUIT_INDEX[lead] + 1) * 13
        can_be_beaten = any(memory.possible_owners[index] & future for index in range(first_higher, suit_end))
        win_prior = UNKNOWN if can_be_beaten else CERTAIN

    if card == QUEEN_OF_SPADES or any(play.card == QUEEN_OF_SPADES for play in trick.plays):
        pig_prior = CERTAIN
    elif memory.possible_owners[Q_INDEX] & future:
        pig_prior = UNKNOWN
    else:
        pig_prior = IMPOSSIBLE
    return win_prior, pig_prior


class DealRecorder:
    def __init__(self, rows: np.ndarray) -> None:
        self.rows = rows
        self.index = 0

    def record(self, observation: PrivateObservation, card: Card, memory: DealMemory) -> None:
        win_prior, pig_prior = rule_priors(observation, card, memory)
        self.rows[self.index] = (
            CARD_INDEX[card], memory.card_locations, len(observation.public.tricks),
            win_prior, pig_prior, 0, 0, 0,
        )
        self.index += 1

    def label(self, deal: Deal) -> None:
        if self.index != 52:
            raise RuntimeError("completed deal must contain 52 recorded actions")
        for trick_number, trick in enumerate(deal.history.public.tricks):
            hearts = sum(play.card.suit == Suit.HEARTS for play in trick.plays)
            pig = any(play.card == QUEEN_OF_SPADES for play in trick.plays)
            for position, play in enumerate(trick.plays):
                index = trick_number * 4 + position
                row = self.rows[index]
                if row["card"] != CARD_INDEX[play.card] or row["X"][row["card"]] != play.seat + 1:
                    raise RuntimeError("action record does not match completed trick")
                row["won"] = play.seat == trick.winner
                row["hearts"] = hearts
                row["pig"] = pig


class RecordingRandom(RandomStrategy):
    def __init__(self, seed: int, recorder: DealRecorder) -> None:
        super().__init__(seed)
        self.memory = DealMemory()
        self.recorder = recorder

    def choose_play(self, observation: PrivateObservation) -> Card:
        self.memory.update(observation)
        card = super().choose_play(observation)
        self.recorder.record(observation, card, self.memory)
        return card


def seeds_for_deal(master_seed: int, deal_number: int) -> tuple[int, tuple[int, ...]]:
    rng = Random(f"E01:{master_seed}:{deal_number}")
    return rng.getrandbits(64), tuple(rng.getrandbits(64) for _ in range(4))


def simulate_deal(master_seed: int, deal_number: int, rules: RuleSet, rows: np.ndarray) -> None:
    deal_seed, strategy_seeds = seeds_for_deal(master_seed, deal_number)
    recorder = DealRecorder(rows)
    players = tuple(Player(PlayerState(seat), RecordingRandom(seed, recorder))
                    for seat, seed in enumerate(strategy_seeds))
    deal = Deal(players, rules, deal_seed, deal_number)
    deal.run()
    recorder.label(deal)


def validate_records(rows: np.ndarray, count: int) -> None:
    if len(rows) != count * 52:
        raise RuntimeError("incorrect number of recorded plays")
    if not np.all(np.bincount(rows["card"], minlength=52) == count):
        raise RuntimeError("every card must be played once per deal")
    won = rows["won"].astype(bool)
    if np.count_nonzero(won) != count * 13:
        raise RuntimeError("incorrect number of trick winners")
    if rows["hearts"][won].sum() != 13 * count or rows["pig"][won].sum() != count:
        raise RuntimeError("incorrect total penalty cards captured")
    if np.any(won & (rows["win_prior"] == IMPOSSIBLE)) or np.any(~won & (rows["win_prior"] == CERTAIN)):
        raise RuntimeError("rule-derived win prior contradicted game result")
    pig = rows["pig"].astype(bool)
    if np.any(pig & (rows["pig_prior"] == IMPOSSIBLE)) or np.any(~pig & (rows["pig_prior"] == CERTAIN)):
        raise RuntimeError("rule-derived pig prior contradicted game result")


def chunk_name(start: int, count: int) -> str:
    return f"{start:09d}-{start + count - 1:09d}.npz"


def simulate_chunk(start: int, count: int, seed: int, path: str) -> tuple[int, int, float]:
    began = perf_counter()
    rules = RuleSet.standard()
    rows = np.empty(count * 52, dtype=RECORD_DTYPE)
    for offset in range(count):
        simulate_deal(seed, start + offset, rules, rows[offset * 52:(offset + 1) * 52])
    validate_records(rows, count)
    target = Path(path)
    temporary = target.with_suffix(".part")
    with temporary.open("wb") as file:
        np.savez_compressed(file, records=rows)
    temporary.replace(target)
    return start, count, perf_counter() - began


def experiment_config(seed: int, chunk_size: int) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "chunk_size": chunk_size,
        "ruleset": RuleSet.standard().to_dict(),
        "strategy": "four independent RandomStrategy instances",
        "seed_derivation": "Random(f'E01:{master_seed}:{deal_number}').getrandbits(64), game deal seed then four strategy seeds",
        "card_location_encoding": {"0": "unknown", "1..4": "known holder seat+1", "-4..-1": "played by -seat-1"},
        "prior_encoding": dict(enumerate(PRIOR_NAMES)),
    }


def run_experiment(deals: int, seed: int, chunk_size: int, workers: int, output: Path) -> None:
    if deals <= 0 or chunk_size <= 0 or workers <= 0:
        raise ValueError("deal count, chunk size and worker count must be positive")
    output.mkdir(parents=True, exist_ok=True)
    data = output / "data"
    data.mkdir(exist_ok=True)
    config_path = output / "config.json"
    config = experiment_config(seed, chunk_size)
    normalized = json.loads(json.dumps(config))
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != normalized:
        raise ValueError("output directory contains an incompatible experiment configuration")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    chunks = []
    pending = []
    completed = 0
    for start in range(1, deals + 1, chunk_size):
        count = min(chunk_size, deals - start + 1)
        path = data / chunk_name(start, count)
        chunks.append({"start": start, "deals": count, "path": f"data/{path.name}"})
        if path.exists():
            completed += count
        else:
            pending.append((start, count, seed, str(path)))

    started = perf_counter()
    print(f"E01: {completed:,}/{deals:,} deals already collected; {workers} workers", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(simulate_chunk, *args) for args in pending]
            for future in as_completed(futures):
                start, count, elapsed = future.result()
                completed += count
                print(f"{completed:,}/{deals:,} deals | chunk {start:,}, {elapsed:.1f}s", flush=True)

    from .e01_report import summarize

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "deals": deals,
        "plays": 52 * deals,
        "chunks": chunks,
        "collection_elapsed_seconds": perf_counter() - started,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summarize(output, manifest)
    print(f"Results: {output.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deals", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_experiment(args.deals, args.seed, args.chunk_size, args.workers, args.output)


if __name__ == "__main__":
    main()
