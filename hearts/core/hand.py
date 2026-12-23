from dataclasses import dataclass, field
from collections.abc import Iterator

from .card import Card, Suit


@dataclass(slots=True)
class Hand:
    cards: list[Card] = field(default_factory=list)

    def add(self, card: Card) -> None:
        self.cards.append(card)

    def remove(self, card: Card) -> None:
        self.cards.remove(card)

    def of_suit(self, suit: Suit) -> tuple[Card, ...]:
        return tuple(card for card in self.cards if card.suit == suit)

    def snapshot(self) -> tuple[Card, ...]:
        return tuple(self.cards)

    def __len__(self) -> int:
        return len(self.cards)

    def __contains__(self, card: Card) -> bool:
        return card in self.cards

    def __iter__(self) -> Iterator[Card]:
        return iter(self.cards)
