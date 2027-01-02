"""Balanced, reproducible nine-agent schedule for E07."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, permutations
from random import Random

from .benchmark import AGENTS


@dataclass(frozen=True)
class Job:
    stage: int
    block: int
    rotation: int
    number: int
    deck: int
    names: tuple[str, ...]
    streams: tuple[int, ...]

    @property
    def key(self):
        return f"{self.stage}_{self.block:03}_{self.rotation}"


def layouts(rng):
    # A cyclic orbit of four-subsets contains each player exactly four times.
    groups = {}
    for table in combinations(range(9), 4):
        orbit = min(tuple(sorted((i + j) % 9 for i in table)) for j in range(9))
        groups.setdefault(orbit, []).append(table)
    orbits = list(groups.values())
    rng.shuffle(orbits)
    for index, group in enumerate(orbits):
        for a, *others in group:
            orders = list(permutations(others))
            rng.shuffle(orders)
            # Half of the orbits get two extra left/right slots, half across/hold.
            for k, order in enumerate(orders):
                yield tuple(AGENTS[i] for i in (a, *order)), (k + 2 * (index % 2)) % 4


def schedule(seed: int, pilot: bool = False) -> list[list[Job]]:
    rng = Random(seed)
    rows = list(layouts(rng))
    stages = []
    for stage in range(4):
        rng.shuffle(rows)
        jobs = []
        if pilot:
            # Exercise all four directions and all agents in a separate small run.
            targets = ((0, 1, 2, 3), (3, 4, 5, 6), (5, 6, 7, 8), (0, 2, 4, 8))
            group = {AGENTS[i] for i in targets[stage]}
            selected = [next(row for row in rows if set(row[0]) == group and row[1] == 0)]
        else:
            selected = rows
        for block, (names, offset) in enumerate(selected):
            deck = rng.getrandbits(64)
            streams = tuple(rng.getrandbits(64) for _ in range(4))
            for r in range(4):
                jobs.append(Job(stage + 1, block, r, 1 + (offset + stage) % 4, deck,
                                names[-r:] + names[:-r], streams[-r:] + streams[:-r]))
        stages.append(jobs)
    validate(stages, pilot)
    return stages


def validate(stages, pilot):
    decks, ordered = set(), set()
    for jobs in stages:
        counts = Counter()
        for i in range(0, len(jobs), 4):
            base = jobs[i]
            if len(set(base.names)) != 4 or base.deck in decks:
                raise ValueError("invalid table or reused deal")
            decks.add(base.deck)
            for r, job in enumerate(jobs[i:i + 4]):
                if (job.deck != base.deck or job.number != base.number or job.rotation != r
                        or job.names != base.names[-r:] + base.names[:-r]
                        or job.streams != base.streams[-r:] + base.streams[:-r]):
                    raise ValueError("bad rotation")
                ordered.add((job.names, job.number))
                counts.update((name, seat, job.number) for seat, name in enumerate(job.names))
        if not pilot and (len(counts) != 144 or set(counts.values()) != {84}
                          or len({j.names for j in jobs}) != 3024):
            raise ValueError("unbalanced stage")
    if len(ordered) != (16 if pilot else 12096) or len(decks) * 4 != len(ordered):
        raise ValueError("incomplete schedule")
