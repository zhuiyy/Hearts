import json
import sys
from collections.abc import Iterable
from typing import TextIO

from hearts.core.card import Card, Suit
from hearts.core.observation import DealPhase, PrivateObservation, PublicState
from hearts.core.results import Scores
from hearts.core.rules import ShootMoonMode

from .evaluation import EvaluationMode


DISPLAY_MODES = ("all", "seat0", "seat1", "seat2", "seat3")
_SUIT_ORDER = {suit: index for index, suit in enumerate(Suit)}
_RANK_NAMES = {11: "J", 12: "Q", 13: "K", 14: "A"}


def format_card(card: Card) -> str:
    return f"{card.suit.value[0].upper()}{_RANK_NAMES.get(card.rank, card.rank)}"


def format_cards(cards: Iterable[Card]) -> str:
    ordered = sorted(cards, key=lambda card: (_SUIT_ORDER[card.suit], card.rank))
    return " ".join(map(format_card, ordered)) or "-"


def format_scores(scores: Scores) -> str:
    return " | ".join(f"S{seat}={score}" for seat, score in enumerate(scores))


class TerminalDisplay:
    """Stream public game events and only the requested seats' private observations."""

    def __init__(self, view: str, step: bool = False, stream: TextIO | None = None) -> None:
        if view not in DISPLAY_MODES:
            raise ValueError("invalid display view")
        self.view = view
        self.seats = tuple(range(4)) if view == "all" else (int(view[-1]),)
        self.step = step
        self._stream = sys.stdout if stream is None else stream
        self._previous: PublicState | None = None
        self._mode = EvaluationMode.FIRST_TO_100

    def _print(self, line: str = "") -> None:
        print(line, file=self._stream, flush=True)

    def on_trial_start(self, trial: int, total: int, mode: EvaluationMode) -> None:
        self._previous = None
        self._mode = mode
        label = "Game" if mode == EvaluationMode.FIRST_TO_100 else "Fixed deal"
        view_label = "All seats" if self.view == "all" else f"Seat {self.seats[0]}"
        self._print(f"\n=== {label} {trial}/{total} | View: {view_label} ===")

    def on_state(self, public: PublicState, observations: tuple[PrivateObservation, ...]) -> None:
        previous = self._previous
        if previous is None:
            self._print(f"RuleSet: {json.dumps(public.ruleset.to_dict(), ensure_ascii=False)}")
        new_deal = previous is None or previous.deal_number != public.deal_number
        if new_deal:
            previous = None
            self._print(f"\n--- Deal {public.deal_number} ---")
            self._print(f"Scores: {format_scores(public.scores)}")
            self._print(f"Pass direction: {public.pass_direction.value}")
            self._show_hands(observations)
            if public.phase == DealPhase.PASSING:
                self._print(f"Passing: choose {public.ruleset.passing.pass_count} cards")

        if previous is not None and previous.phase == DealPhase.PASSING and public.phase == DealPhase.READY:
            self._show_passes(public, observations)
            self._show_hands(observations)

        self._show_plays(public, previous)

        if public.phase == DealPhase.PLAYING:
            self._show_turn(public, observations)
        elif public.phase == DealPhase.SETTLING:
            shooter = public.ruleset.get_moon_shooter(public.tricks)
            if shooter is not None and public.ruleset.scoring.shoot_moon_mode == ShootMoonMode.PLAYER_CHOICE:
                self._print(f"Seat {shooter} shoots the moon and chooses subtract_self or add_to_others")
        elif public.phase == DealPhase.FINISHED:
            self._show_deal_result(public)

        self._previous = public
        if self.step:
            input("Press Enter for next event...")

    def _show_hands(self, observations: tuple[PrivateObservation, ...]) -> None:
        for observation in observations:
            self._print(f"  Seat {observation.seat} hand: {format_cards(observation.hand)}")

    def _show_passes(self, public: PublicState, observations: tuple[PrivateObservation, ...]) -> None:
        records = {
            record for observation in observations for record in observation.pass_history
            if record.deal_number == public.deal_number
        }
        self._print("Passing complete")
        for record in sorted(records, key=lambda record: record.sender):
            self._print(f"  Seat {record.sender} -> Seat {record.receiver}: {format_cards(record.cards)}")

    def _show_plays(self, public: PublicState, previous: PublicState | None) -> None:
        old_tricks = previous.tricks if previous is not None else ()
        for index, trick in enumerate(public.tricks):
            old_trick = old_tricks[index] if index < len(old_tricks) else None
            if old_trick is None:
                self._print(f"\nTrick {index + 1}/13 | Leader: Seat {trick.leader}")
            played = len(old_trick.plays) if old_trick is not None else 0
            for play in trick.plays[played:]:
                self._print(f"  Seat {play.seat} played {format_card(play.card)}")
            if trick.winner is not None and (old_trick is None or old_trick.winner is None):
                points = sum(public.ruleset.scoring.points(play.card) for play in trick.plays)
                self._print(f"  Winner: Seat {trick.winner} | Captured points: {points:+d}")

    def _show_turn(self, public: PublicState, observations: tuple[PrivateObservation, ...]) -> None:
        active = public.current_seat
        context = public.ruleset.play_context(public.tricks)
        hearts = "broken" if context.hearts_broken else "unbroken"
        lead_suit = context.trick.lead_suit
        lead = lead_suit.value if lead_suit is not None else "-"
        self._print(f"  Turn: Seat {active} | Lead suit: {lead} | Hearts: {hearts}")
        for observation in observations:
            if observation.seat == active:
                self._print(f"  Seat {active} hand: {format_cards(observation.hand)}")
                self._print(f"  Seat {active} legal: {format_cards(observation.legal_cards)}")

    def _show_deal_result(self, public: PublicState) -> None:
        result = public.deal_result
        if result is None:
            return
        if result.moon_shooter is not None:
            self._print(f"Shoot the moon: Seat {result.moon_shooter} | Settlement: {result.settlement_choice.value}")
        self._print(f"Deal {public.deal_number} score changes: {format_scores(result.score_deltas)}")
        totals = tuple(score + delta for score, delta in zip(public.scores, result.score_deltas, strict=True))
        self._print(f"Scores after settlement: {format_scores(totals)}")

    def on_trial_end(self, scores: Scores, rankings: Scores, winners: tuple[int, ...], deal_count: int) -> None:
        label = "Game" if self._mode == EvaluationMode.FIRST_TO_100 else "Fixed deal"
        self._print(f"\n{label} complete | Deals: {deal_count}")
        self._print(f"Final scores: {format_scores(scores)}")
        self._print(f"Ranks: {format_scores(rankings)}")
        if winners:
            self._print(f"Winners: {', '.join(f'Seat {seat}' for seat in winners)}")
