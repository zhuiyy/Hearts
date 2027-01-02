"""Encode one seat's observation in the order used by the frozen policy."""
from functools import lru_cache
from math import comb

import numpy as np

from hearts.core.card import Card, Suit
from hearts.core.observation import DealPhase, PrivateObservation

CARDS = tuple(Card(suit, rank) for suit in Suit for rank in range(2, 15))
INDEX = {card: i for i, card in enumerate(CARDS)}


@lru_cache(maxsize=4096)
def marginals(counts, masks, capacities):
    """Uniform owner probabilities given void suits and remaining hand sizes."""
    @lru_cache(None)
    def ways(groups, cap):
        if not groups:
            a, b, c = cap
            return comb(a + b + c, a) * comb(b + c, b)
        mask = groups[0]
        return sum(ways(groups[1:], cap[:j] + (n - 1,) + cap[j + 1:])
                   for j, n in enumerate(cap) if n and mask & (1 << j))

    restricted = tuple(sorted(mask for mask, count in zip(masks, counts)
                              if mask != 7 for _ in range(count)))
    total = ways(restricted, capacities)
    if not total or sum(counts) != sum(capacities):
        raise ValueError("Inconsistent ownership constraints")
    result = []
    for mask, count in zip(masks, counts):
        rest = list(restricted)
        if count and mask != 7:
            rest.remove(mask)
        for j, n in enumerate(capacities):
            # Fix one card of this suit at seat j and count the remaining deals.
            remaining = capacities[:j] + (n - 1,) + capacities[j + 1:]
            possible = count and n and mask & (1 << j)
            result.append(ways(tuple(rest), remaining) / total if possible else 0.)
    ways.cache_clear()
    return tuple(result)


def encode(obs: PrivateObservation):
    public = obs.public
    seat = obs.seat
    passing = public.phase == DealPhase.PASSING
    cards = np.zeros((52, 11), dtype=np.float32)
    cards[[INDEX[c] for c in obs.hand], 0] = 1
    cards[[INDEX[c] for c in (obs.hand if passing else obs.legal_cards)], 1] = 1
    direction = (public.pass_direction.receiver(seat) - seat) % 4
    for record in obs.pass_history:
        if record.deal_number != public.deal_number:
            continue
        if record.sender == seat:
            cards[[INDEX[c] for c in record.cards], 6 + direction] = 1
        elif record.receiver == seat:
            cards[[INDEX[c] for c in record.cards], 10] = 1

    left = [13] * 4
    points = [0] * 4
    void = np.zeros((4, 4), dtype=np.int8)
    played = 0
    for trick in public.tricks:
        for play in trick.plays:
            player = (play.seat - seat) % 4
            i = INDEX[play.card]
            played += 1
            left[player] -= 1
            cards[i, 2 + player] = 1
            cards[i, 6] = played / 52
            lead = INDEX[trick.plays[0].card] // 13
            if i // 13 != lead:
                void[player, lead] = 1
            if trick.winner is not None:
                points[(trick.winner - seat) % 4] += public.ruleset.scoring.points(play.card)

    live = cards[:, 6] == 0
    sent = live[:, None] & (cards[:, 7:10] == 1)
    unknown = live & ~sent.any(1) & (cards[:, 0] == 0)
    counts = unknown.reshape(4, 13).sum(1)
    masks = 7 - void[1:].T @ np.array([1, 2, 4])
    capacities = left[1:] - sent.sum(0)
    prior = marginals(tuple(counts.tolist()), tuple(masks.tolist()), tuple(capacities.tolist()))
    # How many of the highest remaining cards in each suit do we hold in sequence?
    top = np.where(live, cards[:, 0], 1).reshape(4, 13)[:, ::-1]
    control = (top.cumprod(1) * live.reshape(4, 13)[:, ::-1]).sum(1)
    info = np.zeros(54, dtype=np.float32)
    info[:4] = [public.scores[(seat + j) % 4] / public.ruleset.game.score_limit for j in range(4)]
    info[4 + direction] = 1
    info[8:10] = passing, played / 52
    info[10:14] = np.array(left) / 13
    info[14:18] = np.array(points) / 26
    info[18:22] = live.reshape(4, 13).sum(1) / 13
    info[22:38] = void.ravel()
    info[38:42] = control / 13
    info[42:] = prior
    return cards, info
