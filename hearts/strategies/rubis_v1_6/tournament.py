"""Historical V1.6 A on the E05 deal panel, before B2.1."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from hearts.core.deal import Deal
from hearts.core.play import Play
from hearts.core.player import Player, PlayerState
from hearts.core.rules import RuleSet, PassDirection
from ..random.API import RandomStrategy
from ..rubis_v1.memory import CARD_INDEX, CARDS
from ..rubis_v1.sampling import sample_allocations
from ..rubis_v1_5 import vs_win7 as previous
from ..rubis_v1_5.API import RubisV15
from ..rubis_v1_5.playing import world
from hearts.evaluation.experiments.archive import matches_snapshot
from hearts.evaluation.experiments.e05 import collect as e05
from ..win7.API import Win7Strategy
from .API import DEFENCE_BONUS, RubisV16, DefenceScore, lone_collector

HERE = Path(__file__).parent
BASELINE = HERE / "results" / "any_heart_4"
ROOT = HERE / "results" / "break_moon_4"
DEFENCE_EVENT = "winner != collector and hearts >= 1"
SEED, FIXED, PARAMS = previous.SEED, previous.FIXED, previous.PARAMETERS
OPPONENTS = ("win7", "v15", "random")
RULES = RuleSet.standard()
V16_A = partial(RubisV16, keep_max=False)


def config():
    cfg = previous.configuration()
    cfg.update(strategy="rubis_v1_6", opponents=OPPONENTS,
               defence={"event": DEFENCE_EVENT, "bonus": DEFENCE_BONUS})
    for p in (Path(__file__), HERE / "API.py", HERE.parent / "random/API.py"):
        cfg["sha256"][p.relative_to(HERE.parents[1]).as_posix()] = sha256(p.read_bytes()).hexdigest()
    return cfg


def matches_panel(saved):
    """Read-only compatibility for reviewed A panels. Collection needs exact equality."""
    return matches_snapshot(saved, json.loads(json.dumps(config())))


def _baseline_config():
    """Pin the previous own-heart policy and its collector before the scoring change."""
    expected = config()
    expected["defence"] = {"event": "own_hearts >= 1", "bonus": 4}
    expected["sha256"].update({
        "strategies/rubis_v1_6/API.py": "0fd2da3a6ca3dbec4ec19dfc24d2082ff887fb86b99b0f918c484d1d6656cd98",
        "strategies/rubis_v1_6/tournament.py": "a2b73e795085a7c6ec3828cf3817559c8af91ff73ac823eb231eb826b3ffec25",
    })
    return json.loads(json.dumps(expected))


def baseline_available(*, for_analysis=False):
    marker = BASELINE / "config.json"
    if not marker.exists():
        return False
    saved = json.loads(marker.read_text(encoding="utf-8"))
    expected = _baseline_config()
    return matches_snapshot(saved, expected) if for_analysis else saved == expected


def deck_seed(block, n):
    rng = Random(e05.stream_seed(SEED, block, "deck"))
    for _ in range(n):
        seed = rng.getrandbits(64)
    return seed


class PairedPlayer(e05.PairedRubis):
    def __init__(self, policy, block, n, seat, rotation, cache):
        self.pass_seed = e05.stream_seed(SEED, block, n, seat, "pass")
        self.cache = cache
        self.agent = policy(seed=e05.stream_seed(SEED, block, n, seat, "play", rotation), **PARAMS)


def make_deal(opponent, block, n, layout, rot, passes, *, rubis=V16_A):
    order = e05.seats(layout, rot)
    agents = []
    for i, kind in enumerate(order):
        if kind == "W" and opponent == "win7":
            agent = Win7Strategy()
        elif kind == "W" and opponent == "random":
            agent = RandomStrategy(e05.stream_seed(SEED, block, n, i, "random"))
        else:
            policy = rubis if kind == "R" else RubisV15
            agent = PairedPlayer(policy, block, n, i, rot, passes)
        agents.append(agent)
    deal = Deal([Player(PlayerState(i), a) for i, a in enumerate(agents)], RULES, deck_seed(block, n), n)
    deal.deal_cards()
    if deal.state.pass_direction != PassDirection.HOLD:
        deal.pass_cards()
    deal.start_play()
    return deal


@lru_cache(maxsize=64)
def previous_rows(block, layout, rot):
    p = previous.filename(previous.ROOT, block, layout, rot)
    if not p.exists():
        return []
    with gzip.open(p, "rt", encoding="utf-8") as stream:
        return json.load(stream)["deals"]


def advance(agent, obs):
    """Advance exactly the V1.5 outer RNG for an archived non-defence move."""
    agent.memory.update(obs)
    if len(obs.legal_cards) > 1:
        owners = sample_allocations(agent.memory, obs.seat, agent.playing.samples, agent._rng)
        if len(obs.public.tricks[-1].plays) < 3:
            for allocation in owners[:agent.playing.rollouts]:
                world(obs, allocation, agent._rng)


def score_action(agent, obs):
    card = agent.choose_play(obs)
    scores = agent.last_scores
    event = None
    if scores and isinstance(scores[0], DefenceScore):
        plain = min(scores, key=lambda s: (s.current_risk+s.remaining_risk, CARD_INDEX[s.card]))
        event = [obs.seat, len(obs.public.tricks), CARD_INDEX[plain.card], CARD_INDEX[card],
                 plain.break_probability, scores[0].break_probability]
    return card, event


def play(opponent, block, n, layout, rot, passes, memo=None, archive=False):
    deal = make_deal(opponent, block, n, layout, rot, passes)
    events, prefix = [], ()
    expected = None
    row = None
    if archive == "own_heart":
        source = path_for(BASELINE, opponent, block, n, layout, rot)
        if source.exists():
            row = read(source)
    elif archive and opponent == "win7":
        rows = previous_rows(block, layout, rot)
        if n <= len(rows):
            row = rows[n-1]
    if row is not None:
        sent = [[CARD_INDEX[x] for x in p.cards] for p in deal.state.passing]
        if (deal.state.seed, n, sent) != (row["seed"], row["number"], row["passes"]):
            raise ValueError("archived deal or pass mismatch")
        expected = [x for tr in row["tricks"] for x in tr[1:5]]
        prior_events = iter(row.get("defence", ()))
    for i in range(52):
        seat = deal.state.current_seat
        obs = deal.get_observation(seat)
        policy = deal.players[seat].strategy
        event = None
        if not isinstance(policy, e05.PairedRubis):
            card = policy.choose_play(obs)
        else:
            agent = policy.agent
            active = isinstance(agent, RubisV16) and lone_collector(obs) is not None
            if expected is not None and not active:
                advance(agent, obs)
                card = CARDS[expected[i]]
            elif memo is None or (expected is not None and archive == "own_heart"):
                card, event = score_action(agent, obs)
            else:
                # A shared cache is scoped to ONE deck and rotation, with all four
                # seats using identical V1.5 passing. A matching history implies
                # identical private inputs. On defence turns separate both policies.
                key = (seat, prefix, agent._rng.getstate(), active)
                if key not in memo:
                    card, event = score_action(agent, obs)
                    memo[key] = (card, event, agent._rng.getstate())
                else:
                    card, event, state = memo[key]
                    agent.memory.update(obs)
                    agent._rng.setstate(state)
            if event:
                events.append(event)
                if expected is not None and archive == "own_heart":
                    scores = agent.last_scores
                    prior = min(scores, key=lambda s: (
                        s.current_risk + s.remaining_risk - 4 * s.any_heart_probability,
                        CARD_INDEX[s.card],
                    ))
                    plain = next(s for s in scores if CARD_INDEX[s.card] == event[2])
                    if next(prior_events, None) != [
                        seat, event[1], event[2], CARD_INDEX[prior.card],
                        plain.any_heart_probability, prior.any_heart_probability,
                    ]:
                        raise ValueError("archived own-heart decision mismatch")
        k = CARD_INDEX[card]
        if expected is not None and expected[i] != k:
            expected = None
        Play.execute(deal.state, RULES, seat, card)
        prefix += (k,)
    result = deal.settle()
    row = e05.record(deal.history)
    row.update(defence=events, settlement=result.settlement_choice.value if result.settlement_choice else None)
    return row


def path_for(root, opponent, block, n, layout, rot):
    return root / opponent / f"{block:04}_{n:03}_{layout}_{rot}.json.gz"


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def chunk(job):
    root, opponent, block, n, layouts, rot, archive = job
    passes = {}
    memo = {} if opponent == "v15" else None
    for layout in layouts:
        row = play(opponent, block, n, layout, rot, passes, memo, archive)
        p = path_for(root, opponent, block, n, layout, rot)
        tmp = p.with_suffix(".part")
        tmp.write_bytes(gzip.compress(json.dumps(row, separators=(",", ":")).encode(), mtime=0))
        tmp.replace(p)
    return len(layouts)


def pending(root, opponents, blocks, archive):
    # All layouts use the fixed first 12 deals. Tail deals are scheduled only
    # for matches whose cumulative score has not reached 100.
    jobs = []
    for block in range(1, blocks+1):
        for opp in opponents:
            for rot in range(4):
                plan = {}
                for layout in e05.LAYOUTS:
                    n, scores, missing = 1, [0]*4, False
                    while n <= FIXED or (not missing and max(scores) < 100):
                        path = path_for(root, opp, block, n, layout, rot)
                        if not path.exists():
                            plan.setdefault(n, []).append(layout)
                            missing = True
                        elif max(scores) < 100:
                            row = read(path)
                            scores = [x+y for x, y in zip(scores, row["scores"], strict=True)]
                        n += 1
                for n, layouts in plan.items():
                    groups = [layouts] if opp == "v15" else [[x] for x in layouts]
                    jobs.extend((root, opp, block, n, group, rot, archive) for group in groups)
    return jobs


def run(root, opponents, blocks, workers, archive=True):
    if min(workers, blocks) < 1:
        raise ValueError("positive workers and blocks required")
    # Only read a verified prefix. The new panel always requires its own exact config.
    if archive and baseline_available(for_analysis=True):
        archive = "own_heart"
    elif archive and "win7" in opponents:
        meta = previous.ROOT / "config.json"
        archive = meta.exists() and json.loads(meta.read_text(encoding="utf-8")) == json.loads(
            json.dumps(previous.configuration()))
    marker = root / "config.json"
    settings = json.dumps(config(), indent=2)
    if root.resolve() == BASELINE.resolve():
        raise ValueError("the archived panel is read-only")
    if marker.exists() and marker.read_text(encoding="utf-8") != settings:
        raise ValueError("configuration changed, use a new directory")
    if not marker.exists() and root.is_dir() and any(root.iterdir()):
        raise ValueError("missing configuration, use a new directory")
    for opp in opponents:
        (root / opp).mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        marker.write_text(settings, encoding="utf-8")
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        while jobs := pending(root, opponents, blocks, archive):
            # Check the archived panel first, then run longer jobs early.
            jobs.sort(key=lambda j: (j[1] != "win7", j[1] != "v15", -j[4][0].count("R")))
            total = sum(len(j[4]) for j in jobs)
            print(f"{total} outstanding deals, {workers} workers, archive={archive}", flush=True)
            done = 0
            futures = [pool.submit(chunk, j) for j in jobs]
            for future in as_completed(futures):
                done += future.result()
                if done % 20 == 0 or done == total:
                    print(f"{done}/{total} deals, {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--opponents", nargs="+", choices=OPPONENTS, default=list(OPPONENTS))
    parser.add_argument("--no-archive", action="store_true")
    args = parser.parse_args()
    run(args.output, args.opponents, args.blocks, args.workers, not args.no_archive)
