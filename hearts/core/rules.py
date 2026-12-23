import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from enum import Enum
from pathlib import Path

from .card import Card, Suit, TWO_OF_CLUBS, QUEEN_OF_SPADES, JACK_OF_DIAMONDS
from .results import DealResult, SettlementChoice
from .trick import Trick, TrickRecord


class PassDirection(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    ACROSS = "across"
    HOLD = "hold"

    def receiver(self, sender: int) -> int:
        offsets = {self.LEFT: 1, self.RIGHT: -1, self.ACROSS: 2, self.HOLD: 0}
        return (sender + offsets[self]) % 4


class ShootMoonMode(str, Enum):
    SUBTRACT_SELF = "subtract_self"
    ADD_TO_OTHERS = "add_to_others"
    PLAYER_CHOICE = "player_choice"


@dataclass(frozen=True, slots=True)
class PassingRules:
    pass_count: int = 3
    pass_cycle: tuple[PassDirection, ...] = tuple(PassDirection)

    def __post_init__(self) -> None:
        if type(self.pass_count) is not int or not 0 <= self.pass_count <= 13:
            raise ValueError("pass_count must be an integer from 0 to 13")
        if type(self.pass_cycle) is not tuple or not self.pass_cycle:
            raise ValueError("pass_cycle must be a nonempty tuple")
        if any(not isinstance(direction, PassDirection) for direction in self.pass_cycle):
            raise ValueError("pass_cycle contains an invalid direction")

    def direction_for(self, deal_number: int) -> PassDirection:
        if deal_number < 1:
            raise ValueError("deal_number must be positive")
        if self.pass_count == 0:
            return PassDirection.HOLD
        return self.pass_cycle[(deal_number - 1) % len(self.pass_cycle)]


@dataclass(frozen=True, slots=True)
class PlayRules:
    opening_lead: str = "two_of_clubs"
    allow_first_trick_hearts: bool = False
    allow_first_trick_queen_spades: bool = False
    require_hearts_broken: bool = True
    queen_spades_breaks_hearts: bool = False
    allow_queen_spades_before_break: bool = True

    def __post_init__(self) -> None:
        if self.opening_lead != "two_of_clubs":
            raise ValueError("unsupported opening_lead")
        for rule in fields(self):
            if rule.name != "opening_lead" and type(getattr(self, rule.name)) is not bool:
                raise ValueError(f"{rule.name} must be a boolean")


@dataclass(frozen=True, slots=True)
class ScoringRules:
    hearts_points: int = 1
    queen_spades_points: int = 13
    jack_diamonds_points: int = 0
    shoot_moon_mode: ShootMoonMode = ShootMoonMode.PLAYER_CHOICE

    def __post_init__(self) -> None:
        points = (self.hearts_points, self.queen_spades_points, self.jack_diamonds_points)
        if any(type(value) is not int for value in points):
            raise ValueError("card points must be integers")
        if self.hearts_points < 0 or self.queen_spades_points < 0 or self.jack_diamonds_points > 0:
            raise ValueError("hearts and queen points must be nonnegative; jack points must be nonpositive")
        if not isinstance(self.shoot_moon_mode, ShootMoonMode):
            raise ValueError("invalid shoot_moon_mode")
        if self.moon_points <= 0:
            raise ValueError("at least one penalty card must have positive points")

    @property
    def moon_points(self) -> int:
        return 13 * self.hearts_points + self.queen_spades_points

    def points(self, card: Card) -> int:
        if card.suit == Suit.HEARTS:
            return self.hearts_points
        if card == QUEEN_OF_SPADES:
            return self.queen_spades_points
        if card == JACK_OF_DIAMONDS:
            return self.jack_diamonds_points
        return 0


@dataclass(frozen=True, slots=True)
class GameRules:
    score_limit: int = 100
    tie_policy: str = "shared_win"

    def __post_init__(self) -> None:
        if type(self.score_limit) is not int or self.score_limit <= 0:
            raise ValueError("score_limit must be a positive integer")
        if self.tie_policy != "shared_win":
            raise ValueError("unsupported tie_policy")


@dataclass(frozen=True, slots=True)
class PlayContext:
    trick_number: int
    trick: TrickRecord
    hearts_broken: bool


@dataclass(frozen=True, slots=True)
class RuleSet:
    name: str = "standard"
    passing: PassingRules = PassingRules()
    play: PlayRules = PlayRules()
    scoring: ScoringRules = ScoringRules()
    game: GameRules = GameRules()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ruleset name must be nonempty")
        for group, expected in (
            (self.passing, PassingRules), (self.play, PlayRules),
            (self.scoring, ScoringRules), (self.game, GameRules),
        ):
            if not isinstance(group, expected):
                raise ValueError(f"ruleset group must be {expected.__name__}")

    @classmethod
    def from_dict(cls, data: dict) -> "RuleSet":
        if not isinstance(data, dict) or set(data) - {"name", "passing", "play", "scoring", "game"}:
            raise ValueError("invalid ruleset fields")
        if any(not isinstance(data.get(group, {}), dict) for group in ("passing", "play", "scoring", "game")):
            raise ValueError("ruleset groups must be objects")
        try:
            passing = dict(data.get("passing", {}))
            if "pass_cycle" in passing:
                if not isinstance(passing["pass_cycle"], (tuple, list)):
                    raise ValueError("pass_cycle must be an array")
                passing["pass_cycle"] = tuple(PassDirection(value) for value in passing["pass_cycle"])
            scoring = dict(data.get("scoring", {}))
            if "shoot_moon_mode" in scoring:
                scoring["shoot_moon_mode"] = ShootMoonMode(scoring["shoot_moon_mode"])
            return cls(
                name=data.get("name", "standard"),
                passing=PassingRules(**passing),
                play=PlayRules(**data.get("play", {})),
                scoring=ScoringRules(**scoring),
                game=GameRules(**data.get("game", {})),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid ruleset: {error}") from error

    @classmethod
    def load(cls, path: str | Path) -> "RuleSet":
        with Path(path).open(encoding="utf-8") as file:
            return cls.from_dict(json.load(file))

    @classmethod
    def standard(cls) -> "RuleSet":
        return cls.load(Path(__file__).parent / "rulesets" / "standard.json")

    def to_dict(self) -> dict:
        return asdict(self)

    def play_context(self, tricks: Sequence[TrickRecord]) -> PlayContext:
        broken = any(
            play.card.suit == Suit.HEARTS
            or (self.play.queen_spades_breaks_hearts and play.card == QUEEN_OF_SPADES)
            for trick in tricks for play in trick.plays
        )
        return PlayContext(len(tricks), tricks[-1], broken)

    def get_legal_cards(self, hand: Iterable[Card], context: PlayContext) -> tuple[Card, ...]:
        cards = tuple(hand)
        if not cards:
            return ()
        if context.trick_number == 1 and not context.trick.plays:
            return (TWO_OF_CLUBS,) if TWO_OF_CLUBS in cards else ()

        lead_suit = context.trick.lead_suit
        if lead_suit is None:
            if self.play.require_hearts_broken and not context.hearts_broken:
                non_hearts = tuple(card for card in cards if card.suit != Suit.HEARTS)
                return non_hearts or cards
            return cards

        following = tuple(card for card in cards if card.suit == lead_suit)
        if following:
            return following

        if context.trick_number == 1:
            allowed = tuple(
                card for card in cards
                if (self.play.allow_first_trick_hearts or card.suit != Suit.HEARTS)
                and (self.play.allow_first_trick_queen_spades or card != QUEEN_OF_SPADES)
            )
            cards = allowed or cards

        if not context.hearts_broken and not self.play.allow_queen_spades_before_break:
            non_queen = tuple(card for card in cards if card != QUEEN_OF_SPADES)
            return non_queen or cards
        return cards

    def get_trick_winner(self, trick: Trick | TrickRecord) -> int:
        if len(trick.plays) != 4:
            raise ValueError("a complete trick must have four plays")
        if not 0 <= trick.leader < 4 or any(
            play.seat != (trick.leader + offset) % 4 for offset, play in enumerate(trick.plays)
        ):
            raise ValueError("invalid trick play order")
        return max(
            (play for play in trick.plays if play.card.suit == trick.lead_suit),
            key=lambda play: play.card.rank,
        ).seat

    def _captured_cards(self, tricks: Sequence[TrickRecord]) -> list[list[Card]]:
        if len(tricks) != 13:
            raise ValueError("a complete deal must have thirteen tricks")
        captured = [[] for _ in range(4)]
        seen = set()
        leader = tricks[0].leader
        for trick in tricks:
            if trick.leader != leader:
                raise ValueError("a trick must be led by the previous trick's winner")
            winner = self.get_trick_winner(trick)
            if trick.winner != winner or not 0 <= winner < 4:
                raise ValueError("invalid trick winner")
            for play in trick.plays:
                if play.card in seen:
                    raise ValueError("a card has been played more than once")
                seen.add(play.card)
                captured[winner].append(play.card)
            leader = winner
        return captured

    @staticmethod
    def _moon_shooter(captured: list[list[Card]]) -> int | None:
        for seat, cards in enumerate(captured):
            if QUEEN_OF_SPADES in cards and sum(card.suit == Suit.HEARTS for card in cards) == 13:
                return seat
        return None

    def get_moon_shooter(self, tricks: Sequence[TrickRecord]) -> int | None:
        return self._moon_shooter(self._captured_cards(tricks))

    def calculate_scores(
        self, tricks: Sequence[TrickRecord], choice: SettlementChoice | None = None,
    ) -> DealResult:
        captured = self._captured_cards(tricks)
        scores = [sum(self.scoring.points(card) for card in cards) for cards in captured]
        shooter = self._moon_shooter(captured)
        if shooter is None:
            if choice is not None:
                raise ValueError("settlement choice is only allowed after shooting the moon")
            return DealResult(tuple(scores))

        mode = self.scoring.shoot_moon_mode
        if mode == ShootMoonMode.PLAYER_CHOICE:
            if not isinstance(choice, SettlementChoice):
                raise ValueError("shooting the moon requires a valid settlement choice")
        else:
            fixed_choice = SettlementChoice(mode.value)
            if choice is not None and choice is not fixed_choice:
                raise ValueError("settlement choice conflicts with the fixed scoring mode")
            choice = fixed_choice

        points = self.scoring.moon_points
        scores[shooter] -= points
        if choice == SettlementChoice.SUBTRACT_SELF:
            scores[shooter] -= points
        else:
            for seat in range(4):
                if seat != shooter:
                    scores[seat] += points
        return DealResult(tuple(scores), shooter, choice)
