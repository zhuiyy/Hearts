from dataclasses import dataclass, field

from .card import Card, Suit


@dataclass(frozen=True, slots=True)
class CardPlay:
    seat: int
    card: Card


@dataclass(frozen=True, slots=True)
class TrickRecord:
    leader: int
    plays: tuple[CardPlay, ...]
    winner: int | None = None

    @property
    def lead_suit(self) -> Suit | None:
        return self.plays[0].card.suit if self.plays else None

    @property
    def next_seat(self) -> int | None:
        return (self.leader + len(self.plays)) % 4 if len(self.plays) < 4 else None


@dataclass(slots=True)
class Trick:
    leader: int
    plays: list[CardPlay] = field(default_factory=list)
    winner: int | None = None
    _record: TrickRecord | None = field(default=None, init=False, repr=False)

    @property
    def lead_suit(self) -> Suit | None:
        return self.plays[0].card.suit if self.plays else None

    @property
    def next_seat(self) -> int | None:
        return (self.leader + len(self.plays)) % 4 if len(self.plays) < 4 else None

    def add_play(self, play: CardPlay) -> None:
        if self.next_seat is None or play.seat != self.next_seat:
            raise ValueError("card play is out of turn")
        self.plays.append(play)

    def finish(self, winner: int) -> None:
        if len(self.plays) != 4 or self.winner is not None:
            raise ValueError("trick cannot be finished")
        self.winner = winner
        self._record = TrickRecord(self.leader, tuple(self.plays), winner)

    def snapshot(self) -> TrickRecord:
        if self._record is not None:
            return self._record
        return TrickRecord(self.leader, tuple(self.plays), self.winner)
