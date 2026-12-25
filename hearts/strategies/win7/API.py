"""Deterministic Python port of the supplied hearts-ai.js decisions."""

from collections.abc import Callable

from hearts.core.card import Card, QUEEN_OF_SPADES, Suit, TWO_OF_CLUBS
from hearts.core.observation import PrivateObservation
from hearts.core.results import SettlementChoice


# Win7's card numbers use CDSH, whereas Core iterates over CDHS.
CLUBS, DIAMONDS, SPADES, HEARTS = Suit.CLUBS, Suit.DIAMONDS, Suit.SPADES, Suit.HEARTS
SUITS = (CLUBS, DIAMONDS, SPADES, HEARTS)


def _points(card: Card) -> int:
    return 13 if card == QUEEN_OF_SPADES else int(card.suit == HEARTS)


def _by_suit(hand: tuple[Card, ...]) -> dict[Suit, list[Card]]:
    groups = {s: [] for s in SUITS}
    for card in sorted(hand, key=lambda c: c.rank):
        groups[card.suit].append(card)
    return groups


def _pass(hand: tuple[Card, ...], count: int) -> tuple[Card, ...]:
    groups = _by_suit(hand)
    selected = []

    def take(cards: list[Card]) -> None:
        # Re-selecting a card toggles it off, even across different passes.
        for card in reversed(cards):
            if len(selected) == count:
                return
            if card in selected:
                selected.remove(card)
            else:
                selected.append(card)

    take([c for c in groups[SPADES] if c.rank >= 12])
    take([c for c in groups[HEARTS] if c.rank >= 11])
    for suit in (HEARTS, DIAMONDS, CLUBS):
        cards = groups[suit]
        if sum(c.rank < 8 for c in cards) < 2:
            take([c for c in cards if c.rank >= 8])
    for suit in reversed(SUITS):
        if len(groups[suit]) <= count - len(selected):
            take(groups[suit])
    for suit in reversed(SUITS):
        take(groups[suit])

    # Custom pass counts can exhaust the toggle sequence.
    if len(selected) < count:
        selected.extend(c for c in hand if c not in selected)
    return tuple(selected[:count])


def _reduced(cards: list[Card], human_only: bool) -> Card:
    return cards[-2] if human_only and len(cards) > 1 else cards[-1]


def _follow(groups: dict[Suit, list[Card]], table: tuple[Card, ...], first: bool,
            human_only: bool, queen_seen: bool) -> Card:
    following = groups[table[0].suit]
    low, high = following[0], following[-1]
    if first or len(following) == 1:
        return high
    top = max(c.rank for c in table if c.suit == low.suit)
    if len(table) == 3:
        if low.rank > top:
            return low if high == QUEEN_OF_SPADES else high
        # Rank of the lowest card ID, not the lowest rank across suits.
        first_card = next(cards[0] for cards in groups.values() if cards)
        if high.rank > top and first_card.rank < 8:
            cost = sum(map(_points, table))
            if cost == 0 and high != QUEEN_OF_SPADES:
                return high
            if not queen_seen and high.suit == SPADES and cost < 4 and high.rank > 12:
                return high
    if top == 14 and QUEEN_OF_SPADES in following:
        top = 13  # Keep the king out of the safe choices under the ace.
    safe = [c for c in following if c.rank < top]
    if safe:
        return _reduced(safe, human_only)
    return high if low == QUEEN_OF_SPADES else low


def _play(hand: tuple[Card, ...], table: tuple[Card, ...], past: tuple[Card, ...],
          human_only: bool) -> Card:
    groups = _by_suit(hand)
    spades = groups[SPADES]
    public = past + table
    queen_seen = QUEEN_OF_SPADES in public
    first = not past

    if table and groups[table[0].suit]:
        return _follow(groups, table, first, human_only, queen_seen)

    unseen = {s: set(range(2, 15)) for s in SUITS}
    for card in hand + public:
        unseen[card.suit].remove(card.rank)

    def above(card: Card) -> int:
        return sum(rank > card.rank for rank in unseen[card.suit])

    def below(card: Card) -> int:
        return sum(rank < card.rank for rank in unseen[card.suit])

    def best(count: Callable[[Card], int], allow_hearts: bool) -> Suit:
        minima = [cards[0] for s, cards in groups.items() if cards and (allow_hearts or s != HEARTS)]
        if not minima:
            return HEARTS
        return max(minima, key=lambda c: (count(c), -c.rank)).suit

    if table:  # Void in the led suit.
        if not first and QUEEN_OF_SPADES in spades:
            return QUEEN_OF_SPADES
        if queen_seen and spades and spades[-1].rank > 12:
            return spades[-1]
        suit = best(below, not first)
        if first and suit == SPADES and spades[-1] == QUEEN_OF_SPADES:
            if groups[DIAMONDS]:
                suit = DIAMONDS
            elif len(spades) > 1:
                return spades[0]
            else:
                suit = HEARTS
        return _reduced(groups[suit], human_only)

    if TWO_OF_CLUBS in hand:
        return TWO_OF_CLUBS
    if not queen_seen and spades and spades[-1].rank < 12:
        return spades[0]
    broken = any(c.suit == HEARTS for c in public)
    for suit in reversed(SUITS):
        if suit == HEARTS and not broken:
            continue
        cards = groups[suit]
        if cards and above(cards[0]) and not below(cards[0]):
            break
    else:
        suit = best(above, broken)
    card = groups[suit][0]
    if len(hand) > 8 and suit != HEARTS and queen_seen:
        # MidSlot keeps the first encountered card when unseen counts tie.
        threshold = above(card) // 2
        for candidate in hand:
            if candidate.suit == suit and threshold < above(candidate) < above(card):
                card = candidate
    return card


class Win7Strategy:
    def __init__(self, human_offsets: tuple[int, ...] = (1, 2, 3)) -> None:
        if any(offset not in (1, 2, 3) for offset in human_offsets):
            raise ValueError("human_offsets must describe opponents relative to this seat")
        self.human_offsets = human_offsets

    def choose_pass(self, observation: PrivateObservation) -> tuple[Card, ...]:
        return _pass(observation.hand, observation.public.ruleset.passing.pass_count)

    def choose_play(self, observation: PrivateObservation) -> Card:
        legal = observation.legal_cards
        if len(legal) == 1:
            return legal[0]
        tricks = observation.public.tricks
        past = tuple(p.card for t in tricks[:-1] for p in t.plays)
        table = tuple(p.card for p in tricks[-1].plays)
        # Extend the original single-human defence to any lone opposing collector.
        collectors = {
            (t.winner - observation.seat) % 4 for t in tricks[:-1]
            if t.winner is not None and any(_points(p.card) for p in t.plays)
        }
        human_only = len(collectors) == 1 and not collectors.isdisjoint(self.human_offsets)
        choice = _play(observation.hand, table, past, human_only)
        # Custom rules can prohibit a card that is legal under standard rules.
        return choice if choice in legal else legal[0]

    def choose_settlement(self, observation: PrivateObservation) -> SettlementChoice:
        return SettlementChoice.SUBTRACT_SELF


def create_strategy(seed: int | None = None, *, human_offsets: tuple[int, ...] = (1, 2, 3)) -> Win7Strategy:
    return Win7Strategy(human_offsets)
