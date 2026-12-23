from collections.abc import Sequence
from random import Random

from .deal import Deal
from .history import GameHistory
from .observation import DealObserver
from .player import Player, PlayerState, Strategy
from .results import DealResult, GameResult, rank_scores
from .rules import RuleSet
from .state import GameState


class Game:
    def __init__(self, strategies: Sequence[Strategy], ruleset: RuleSet, seed: int) -> None:
        if len(strategies) != 4 or len({id(strategy) for strategy in strategies}) != 4:
            raise ValueError("four independent strategy instances are required")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.players = tuple(Player(PlayerState(seat), strategy) for seat, strategy in enumerate(strategies))
        self.state = GameState(ruleset, seed, tuple(player.state for player in self.players))
        self._rng = Random(seed)
        self._active_deal: Deal | None = None

    def play_deal(self, observer: DealObserver | None = None) -> DealResult:
        if self.state.result is not None:
            raise ValueError("game has already ended")
        if self._active_deal is None:
            self._active_deal = Deal(
                self.players, self.state.ruleset, self._rng.getrandbits(64),
                len(self.state.deal_history) + 1, self.state.deal_history,
            )
            self.state.current_deal = self._active_deal.state

        result = self._active_deal.run(observer)
        history = self._active_deal.history
        for player, delta in zip(self.state.players, result.score_deltas, strict=True):
            player.score += delta
        self.state.deal_history.append(history)
        self._active_deal = None

        if max(self.state.scores) >= self.state.ruleset.game.score_limit:
            rankings = rank_scores(self.state.scores)
            self.state.result = GameResult(
                self.state.scores, rankings,
                tuple(seat for seat, rank in enumerate(rankings) if rank == 1),
                len(self.state.deal_history),
            )
        return result

    def run(self, observer: DealObserver | None = None) -> GameResult:
        while self.state.result is None:
            self.play_deal(observer)
        return self.state.result

    @property
    def history(self) -> GameHistory:
        return GameHistory(
            self.state.ruleset, self.state.seed, tuple(self.state.deal_history), self.state.result,
        )
