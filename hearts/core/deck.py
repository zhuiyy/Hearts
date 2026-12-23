from random import Random

from .card import Card, Suit


class Deck:
    def __init__(self, cards: list[Card]) -> None:
        self._cards = list(cards)

    @classmethod
    def standard(cls) -> "Deck":
        return cls([Card(suit, rank) for suit in Suit for rank in range(2, 15)])

    def shuffle(self, rng: Random) -> None:
        rng.shuffle(self._cards)

    def draw(self) -> Card:
        return self._cards.pop()

    def __len__(self) -> int:
        return len(self._cards)
