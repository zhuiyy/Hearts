from dataclasses import dataclass
from enum import Enum


class Suit(str, Enum):
    CLUBS = "clubs"
    DIAMONDS = "diamonds"
    HEARTS = "hearts"
    SPADES = "spades"


@dataclass(frozen=True, slots=True)
class Card:
    suit: Suit
    rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.suit, Suit):
            raise ValueError("suit must be a Suit")
        if type(self.rank) is not int or not 2 <= self.rank <= 14:
            raise ValueError("rank must be an integer from 2 to 14")


TWO_OF_CLUBS = Card(Suit.CLUBS, 2)
QUEEN_OF_SPADES = Card(Suit.SPADES, 12)
JACK_OF_DIAMONDS = Card(Suit.DIAMONDS, 11)
