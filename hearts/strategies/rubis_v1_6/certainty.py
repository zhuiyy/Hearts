"""Prove a split after the queen settles, using only the acting seat's memory."""

from itertools import product

from hearts.core.card import Card, Suit
from hearts.core.observation import PrivateObservation
from ..rubis_v1.memory import CARDS, DealMemory


def _feasible(owners: dict[int, int], counts: list[int]) -> bool:
    # Hall's condition on the four seats, with one slot per remaining card.
    if not all(owners.values()):
        return False
    for seats in range(1, 15):
        capacity = sum(n for s, n in enumerate(counts) if seats & (1 << s))
        if sum(not (mask & ~seats) for mask in owners.values()) > capacity:
            return False
    return True


def _can_avoid_hearts(memory: DealMemory, owners: dict[int, int], later: list[int]) -> bool:
    # With a non-heart lead each seat can avoid hearts iff it owns a non-heart.
    options = [
        [i for i, mask in owners.items() if mask & (1 << s) and CARDS[i].suit != Suit.HEARTS]
        for s in later
    ]
    for replies in product(*options):
        if len(set(replies)) != len(replies):
            continue
        forced = {i: 1 << s for s, i in zip(later, replies)}
        if _feasible(owners | forced, memory.remaining_counts):
            return True
    return False


def guaranteed_split(
    obs: PrivateObservation, memory: DealMemory, card: Card, collector: int
) -> bool:
    """Exclude both a scoreless trick and a legal win by the sole point taker."""
    trick = obs.public.tricks[-1]
    lead = trick.lead_suit or card.suit
    table = [(p.seat, p.card) for p in trick.plays] + [(obs.seat, card)]
    rank, winner = max((c.rank, s) for s, c in table if c.suit == lead)
    later = [(trick.leader + j) % 4 for j in range(len(table), 4)]
    # Memory precedes our action. Our cards are fixed, so keeping our slot and
    # the candidate together does not affect any possible opponent assignment.
    owners = {i: mask for i, mask in enumerate(memory.possible_owners) if mask}
    if not any(c.suit == Suit.HEARTS for _, c in table):
        if _can_avoid_hearts(memory, owners, later):
            return False
    if collector not in later and winner != collector:
        return True

    suit = [i for i in owners if CARDS[i].suit == lead]
    # Either the collector already leads or must overtake. Other seats can
    # duck with a smaller follow, or discard only if they really can be void.
    if collector in later:
        winners = [i for i in suit if owners[i] & (1 << collector) and CARDS[i].rank > rank]
    else:
        winners = [None]
    others = [s for s in later if s != collector]
    for high in winners:
        limit = rank if high is None else CARDS[high].rank
        replies = [
            [None] + [i for i in suit if owners[i] & (1 << s) and CARDS[i].rank < limit]
            for s in others
        ]
        for cards in product(*replies):
            follows = [i for i in cards if i is not None]
            if len(set(follows)) != len(follows):
                continue
            possible = owners.copy()
            if high is not None:
                possible[high] = 1 << collector
            for s, i in zip(others, cards):
                if i is None:
                    for k in suit:
                        possible[k] &= ~(1 << s)
                else:
                    possible[i] = 1 << s
            if _feasible(possible, memory.remaining_counts):
                return False
    return True
