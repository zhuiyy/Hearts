import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from random import Random
from statistics import mean
from typing import Protocol

from hearts.core.deal import Deal
from hearts.core.game import Game
from hearts.core.history import GameHistory
from hearts.core.observation import DealObserver
from hearts.core.player import Player, PlayerState, Strategy
from hearts.core.results import Scores, rank_scores
from hearts.core.rules import RuleSet


class EvaluationMode(str, Enum):
    FIXED_DEALS = "fixed_deals"
    FIRST_TO_100 = "first_to_100"


class EvaluationObserver(DealObserver, Protocol):
    def on_trial_start(self, trial: int, total: int, mode: EvaluationMode) -> None: ...

    def on_trial_end(self, scores: Scores, rankings: Scores, winners: tuple[int, ...], deal_count: int) -> None: ...


@dataclass(frozen=True, slots=True)
class StrategySpec:
    name: str
    factory: Callable[..., Strategy]
    parameters: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip() or not callable(self.factory):
            raise ValueError("strategy requires a name and a callable factory")
        if not isinstance(self.parameters, dict) or "seed" in self.parameters:
            raise ValueError("strategy parameters must be a dictionary without seed")
        if any(not isinstance(key, str) for key in self.parameters):
            raise ValueError("strategy parameter names must be strings")
        json.dumps(self.parameters, allow_nan=False)

    def create(self, seed: int) -> Strategy:
        return self.factory(seed=seed, **self.parameters)

    def describe(self) -> dict:
        return {
            "name": self.name,
            "factory": f"{self.factory.__module__}.{self.factory.__qualname__}",
            "parameters": json.loads(json.dumps(self.parameters, allow_nan=False)),
        }


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    mode: EvaluationMode
    count: int
    strategies: tuple[StrategySpec, ...]
    seed: int
    ruleset: RuleSet = field(default_factory=RuleSet.standard)
    save_history: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.mode, EvaluationMode):
            raise ValueError("invalid evaluation mode")
        if type(self.count) is not int or self.count <= 0:
            raise ValueError("count must be a positive integer")
        if len(self.strategies) != 4:
            raise ValueError("exactly four strategy entries are required")
        if any(not isinstance(strategy, StrategySpec) for strategy in self.strategies):
            raise ValueError("strategies must be StrategySpec entries")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if not isinstance(self.ruleset, RuleSet) or type(self.save_history) is not bool:
            raise ValueError("invalid ruleset or save_history")

    def describe(self) -> dict:
        return {
            "mode": self.mode.value,
            "count": self.count,
            "seed": self.seed,
            "ruleset": self.ruleset.to_dict(),
            "save_history": self.save_history,
            "strategies": [strategy.describe() for strategy in self.strategies],
        }


@dataclass(frozen=True, slots=True)
class TrialResult:
    trial: int
    game_seed: int
    deal_seeds: tuple[int, ...]
    strategy_slots_by_seat: tuple[int, ...]
    strategy_seeds_by_seat: tuple[int, ...]
    scores: Scores
    rankings: Scores
    winners: tuple[int, ...]
    threshold_seats: tuple[int, ...]
    deal_count: int
    fixed_deal_number: int | None = None


@dataclass(frozen=True, slots=True)
class Performance:
    appearances: int
    total_score: int
    mean_score: float | None
    mean_rank: float | None
    first_place_count: int | None
    win_rate: float | None
    mean_game_length: float | None
    threshold_count: int | None


@dataclass(frozen=True, slots=True)
class SeatStatistics:
    seat: int
    performance: Performance


@dataclass(frozen=True, slots=True)
class StrategyStatistics:
    slot: int
    name: str
    performance: Performance
    fixed_deals_rank: int | None
    by_seat: tuple[SeatStatistics, ...]


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    config: dict
    trials: tuple[TrialResult, ...]
    statistics: tuple[StrategyStatistics, ...]
    histories: tuple[GameHistory, ...] = ()

    def export_json(self, path: str | Path) -> None:
        with Path(path).open("w", encoding="utf-8") as file:
            json.dump(asdict(self), file, indent=2, ensure_ascii=False, allow_nan=False)


class Evaluation:
    def __init__(self, config: EvaluationConfig) -> None:
        self.config = config

    def run(self, observer: EvaluationObserver | None = None) -> EvaluationResult:
        config = self.config
        seed_rng = Random(config.seed)
        game_rng = Random(seed_rng.getrandbits(64))
        strategy_rng = Random(seed_rng.getrandbits(64))
        trials = []
        histories = []

        for index in range(config.count):
            rotation = index % 4
            if rotation == 0:
                game_seed = game_rng.getrandbits(64)
                strategy_seeds = tuple(strategy_rng.getrandbits(64) for _ in range(4))
            slots = tuple((seat - rotation) % 4 for seat in range(4))
            seeds = tuple(strategy_seeds[slot] for slot in slots)
            strategies = tuple(config.strategies[slot].create(seed) for slot, seed in zip(slots, seeds, strict=True))

            if observer is not None:
                observer.on_trial_start(index + 1, config.count, config.mode)

            if config.mode == EvaluationMode.FIXED_DEALS:
                # Each rotation in a block uses identical cards and passing direction.
                # Successive blocks cycle through the configured passing directions.
                deal_number = index // 4 + 1
                players = tuple(Player(PlayerState(seat), strategy) for seat, strategy in enumerate(strategies))
                deal_seed = Random(game_seed).getrandbits(64)
                deal = Deal(players, config.ruleset, deal_seed, deal_number)
                result = deal.run(observer)
                scores = result.score_deltas
                rankings = rank_scores(scores)
                trial = TrialResult(
                    index + 1, game_seed, (deal_seed,), slots, seeds, scores,
                    rankings, (), (), 1, deal_number,
                )
                history = GameHistory(config.ruleset, game_seed, (deal.history,), None)
            else:
                game = Game(strategies, config.ruleset, game_seed)
                result = game.run(observer)
                history = game.history
                trial = TrialResult(
                    index + 1, game_seed, tuple(deal.seed for deal in history.deals),
                    slots, seeds, result.final_scores, result.rankings, result.winners,
                    tuple(seat for seat, score in enumerate(result.final_scores)
                          if score >= config.ruleset.game.score_limit),
                    result.deal_count,
                )

            trials.append(trial)
            if observer is not None:
                observer.on_trial_end(trial.scores, trial.rankings, trial.winners, trial.deal_count)
            if config.save_history:
                histories.append(history)

        statistics = self._summarize(tuple(trials))
        return EvaluationResult(config.describe(), tuple(trials), statistics, tuple(histories))

    def _summarize(self, trials: tuple[TrialResult, ...]) -> tuple[StrategyStatistics, ...]:
        observations = tuple(
            tuple((trial, trial.strategy_slots_by_seat.index(slot)) for trial in trials)
            for slot in range(4)
        )
        performance = tuple(self._performance(entries) for entries in observations)
        fixed = self.config.mode == EvaluationMode.FIXED_DEALS
        overall_ranks = rank_scores(tuple(item.total_score for item in performance)) if fixed else None
        statistics = []
        for slot, spec in enumerate(self.config.strategies):
            by_seat = []
            for seat in range(4):
                entries = tuple(entry for entry in observations[slot] if entry[1] == seat)
                by_seat.append(SeatStatistics(seat, self._performance(entries)))
            statistics.append(StrategyStatistics(
                slot, spec.name, performance[slot], overall_ranks[slot] if fixed else None,
                tuple(by_seat),
            ))
        return tuple(statistics)

    def _performance(self, entries: tuple[tuple[TrialResult, int], ...]) -> Performance:
        scores = [trial.scores[seat] for trial, seat in entries]
        ranks = [trial.rankings[seat] for trial, seat in entries]
        count = len(entries)
        total = sum(scores)
        game_mode = self.config.mode == EvaluationMode.FIRST_TO_100
        wins = sum(seat in trial.winners for trial, seat in entries) if game_mode else None
        thresholds = sum(seat in trial.threshold_seats for trial, seat in entries) if game_mode else None
        return Performance(
            count, total, mean(scores) if count else None, mean(ranks) if count else None,
            wins, wins / count if game_mode and count else None,
            mean(trial.deal_count for trial, _ in entries) if game_mode and count else None,
            thresholds,
        )
