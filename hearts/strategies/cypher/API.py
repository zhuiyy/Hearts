"""Prefer hearts while preserving safe queen plays chosen by Rubis V1.6."""

from dataclasses import replace
from itertools import product

from hearts.core.card import QUEEN_OF_SPADES, Card, Suit
from hearts.core.observation import PrivateObservation
from ..rubis_v1.memory import CARDS, DealMemory
from ..rubis_v1_6.API import RubisV16
from ..rubis_v1_6.certainty import _feasible


def _forced_cover(memory: DealMemory, seat: int, lead: Card) -> bool:
    """True if no feasible allocation lets all three opponents duck this lead."""
    owners = {i: mask for i, mask in enumerate(memory.possible_owners) if mask}
    suit = [i for i in owners if CARDS[i].suit == lead.suit]
    opponents = [s for s in range(4) if s != seat]
    options = [
        [i for i in suit if CARDS[i].rank < lead.rank and owners[i] & (1 << s)] + [None]
        for s in opponents
    ]
    for replies in product(*options):
        lower = [i for i in replies if i is not None]
        if len(lower) != len(set(lower)):
            continue
        # A discard requires a void in the entire suit. All three replies
        # must fit the same deal, including the cards of every other suit.
        possible = owners.copy()
        for s, reply in zip(opponents, replies):
            if reply is None:
                for i in suit:
                    possible[i] &= ~(1 << s)
            else:
                possible[reply] = 1 << s
        if _feasible(possible, memory.remaining_counts):
            return False
    return True


class Cypher(RubisV16):
    def choose_play(self, observation: PrivateObservation) -> Card:
        legal = observation.legal_cards
        hearts = tuple(c for c in legal if c.suit == Suit.HEARTS)
        if not hearts or len(hearts) == len(legal):
            return super().choose_play(observation)

        leading = not observation.public.tricks[-1].plays
        queen_legal = QUEEN_OF_SPADES in legal
        if queen_legal:
            original = super().choose_play(observation)
            # With both hearts and the queen legal, a non-lead is always off-suit.
            if original == QUEEN_OF_SPADES and (
                not leading or _forced_cover(self.memory, observation.seat, original)
            ):
                return original
        elif leading:
            self.memory.update(observation)

        candidates = hearts
        if leading:
            low = min(hearts, key=lambda c: c.rank)
            if _forced_cover(self.memory, observation.seat, low):
                self.last_scores = ()
                return low
            candidates = tuple(c for c in legal if c.suit != Suit.HEARTS)

        if queen_legal:
            # Holding the queen disables V1.6's cross-card defence adjustments.
            # Reuse the same ranking and draws instead of sampling a second time.
            self.last_scores = tuple(s for s in self.last_scores if s.card in candidates)
            return self.last_scores[0].card
        return super().choose_play(replace(observation, legal_cards=candidates))


def create_strategy(seed: int | None = None, **parameters) -> Cypher:
    return Cypher(seed=seed, **parameters)
