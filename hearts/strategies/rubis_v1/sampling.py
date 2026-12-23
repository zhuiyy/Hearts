"""Uniform complete card allocations subject to DealMemory's hard constraints."""

from functools import cache
from random import Random

import numpy as np

from .memory import DealMemory


def sample_allocations(memory: DealMemory, seat: int, count: int, rng: Random) -> np.ndarray:
    """Return (count, 52) owners, with -1 for every already played card."""
    if count <= 0:
        raise ValueError("sample count must be positive")
    opponents = tuple(player for player in range(4) if player != seat)
    locations = np.asarray(memory.card_locations, dtype=np.int8)
    fixed = np.where(locations > 0, locations - 1, -1)
    capacities = tuple(memory.remaining_counts[player] - int((fixed == player).sum())
                       for player in opponents)
    unknown = sorted(np.flatnonzero(locations == 0),
                     key=lambda card: memory.possible_owners[card].bit_count())
    allowed = tuple(tuple(index for index, player in enumerate(opponents)
                          if memory.possible_owners[card] & (1 << player)) for card in unknown)
    if (any(capacity < 0 for capacity in capacities) or sum(capacities) != len(unknown)
            or int((fixed == seat).sum()) != memory.remaining_counts[seat]):
        raise ValueError("inconsistent remaining card capacities")

    @cache
    def branches(remaining: tuple[int, ...]) -> tuple[tuple[int, tuple[int, ...], int], ...]:
        index = len(unknown) - sum(remaining)
        if index == len(unknown):
            return ()
        result = []
        for owner in allowed[index]:
            if remaining[owner]:
                after = list(remaining)
                after[owner] -= 1
                after = tuple(after)
                completions = ways(after)
                if completions:
                    result.append((owner, after, completions))
        return tuple(result)

    @cache
    def ways(remaining: tuple[int, ...]) -> int:
        return sum(branch[2] for branch in branches(remaining)) if any(remaining) else 1

    if not ways(capacities):
        raise ValueError("Memory has no feasible complete card allocation")
    result = np.broadcast_to(fixed, (count, 52)).copy()
    for sample in result:
        remaining = capacities
        for card in unknown:
            possibilities = branches(remaining)
            draw = rng.randrange(ways(remaining))
            for owner, after, completions in possibilities:
                if draw < completions:
                    sample[card] = opponents[owner]
                    remaining = after
                    break
                draw -= completions
    return result
