"""Historical full-deal B versus B2.1, before the default changed to B2."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from hearts.core.play import Play
from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX
from hearts.evaluation.experiments.e05.analysis import replay
from .. import tournament as panel
from ..API import RubisV16, _keep_high_heart, lone_collector
from . import check_b21

ROOT = panel.ROOT.parent / "unanimous_20261225"
OPPONENTS = ("v15", "win7")


class HistoricalB(RubisV16):
    """Replay the original all-ranks guard before the queen appears."""

    def __init__(self, **parameters):
        super().__init__(keep_max=False, **parameters)

    def choose_play(self, observation):
        card = super().choose_play(observation)
        if not self.last_scores:
            return card
        self.last_scores = _keep_high_heart(observation, self.last_scores, early_ak=False)
        return self.last_scores[0].card


POLICIES = {"new": HistoricalB, "old": check_b21.HistoricalB21}


def configuration():
    cfg = panel.config()
    cfg.update(opponents=OPPONENTS, policies=list(POLICIES), blocks=4)
    for name in (__file__, check_b21.__file__):
        path = Path(name)
        cfg["sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    return json.loads(json.dumps(cfg))


def check_sources():
    saved = json.loads((panel.ROOT / "config.json").read_text(encoding="utf-8"))
    if not panel.matches_panel(saved) or not panel.baseline_available(for_analysis=True):
        raise ValueError("unrecognized historical control")


def play(opp, key, policy, passes, cache):
    # All Rubis seats share the original pass policy and per-seat play streams.
    deal = panel.make_deal(opp, *key, passes, rubis=panel.V16_A)
    source = panel.ROOT if opp == "win7" else panel.BASELINE
    path = panel.path_for(source, opp, *key)
    expected = None
    if path.exists():
        row = panel.read(path)
        sent = [[CARD_INDEX[c] for c in rec.cards] for rec in deal.state.passing]
        if (row["seed"], row["number"], row["passes"]) != (deal.state.seed, key[1], sent):
            raise ValueError("archive deal or pass mismatch")
        expected = [x for tr in row["tricks"] for x in tr[1:5]]
    prefix = ()
    changes = []
    for i in range(52):
        seat = deal.state.current_seat
        obs = deal.get_observation(seat)
        player = deal.players[seat].strategy
        if not isinstance(player, panel.PairedPlayer):
            card = player.choose_play(obs)
        else:
            agent = player.agent
            rubis = isinstance(agent, RubisV16)
            collector = lone_collector(obs) if rubis else None
            old = expected[i] if expected is not None else None
            # Before the first divergence, replay only actions unaffected by either
            # guard or the change from the historical own-heart reward to A.
            needs_guard = (rubis and old is not None and 26 <= old <= 38
                           and policy == "new" and i % 4 and len(obs.legal_cards) > 1)
            if old is not None and collector is None and not needs_guard:
                panel.advance(agent, obs)
                card = CARDS[old]
            elif len(obs.legal_cards) == 1:
                card = agent.choose_play(obs)
            else:
                # Cache is local to one deal, rotation and identical post-pass hands.
                # Outside A's active window, both score functions are exactly V1.5.
                tag = (prefix, collector, agent._rng.getstate())
                if tag not in cache:
                    agent.choose_play(obs)
                    cache[tag] = agent.last_scores, agent._rng.getstate()
                else:
                    agent.memory.update(obs)
                    agent._rng.setstate(cache[tag][1])
                scores = cache[tag][0]
                ranked = scores
                if rubis and policy == "new":
                    ranked = _keep_high_heart(obs, scores, early_ak=False)
                elif collector is not None:
                    ranked = check_b21._keep_b21(obs, agent.memory, scores, collector)
                card = ranked[0].card
                if card != scores[0].card:
                    changes.append([i, seat, CARD_INDEX[scores[0].card], CARD_INDEX[card]])
        x = CARD_INDEX[card]
        if expected is not None and expected[i] != x:
            expected = None
        Play.execute(deal.state, panel.RULES, seat, card)
        prefix += (x,)
    deal.settle()
    result = panel.e05.record(deal.history)
    result["scores"] = list(result["scores"])
    result["changes"] = changes
    replay(result)
    return result


def chunk(job):
    root, opp, b, n, rot, pairs = job
    passes, cache = {}, {}
    for layout, policy in pairs:
        key = b, n, layout, rot
        row = play(opp, key, policy, passes, cache)
        path = panel.path_for(root / policy, opp, *key)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(gzip.compress(json.dumps(row).encode(), mtime=0))
        tmp.replace(path)
    return len(pairs)


def pilot():
    check_sources()
    for opp, key in (("win7", (3, 9, "WRRR", 0)), ("v15", (1, 4, "WRRR", 1))):
        passes, cache = {}, {}
        for policy, cls in POLICIES.items():
            row = play(opp, key, policy, passes, cache)
            deal = panel.make_deal(opp, *key, {}, rubis=cls)
            for _ in range(52):
                deal.play_next()
            deal.settle()
            expected = panel.e05.record(deal.history)
            if any(row[k] != v for k, v in json.loads(json.dumps(expected)).items()):
                raise ValueError("pilot differs from uncached play")
            print(opp, key, policy, row["changes"], row["scores"], flush=True)


def jobs(root):
    groups = {}
    for policy in POLICIES:
        for _, opp, b, n, layouts, rot, _ in panel.pending(root / policy, OPPONENTS, 4, False):
            for layout in layouts:
                group = (opp, b, n, rot, layout if opp == "win7" else "")
                groups.setdefault(group, []).append((layout, policy))
    return [(root, *k[:4], pairs) for k, pairs in groups.items()]


def run(root, workers):
    check_sources()
    marker = root / "config.json"
    cfg = configuration()
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != cfg:
            raise ValueError("configuration changed, use a new directory")
    else:
        root.mkdir(parents=True, exist_ok=False)
        marker.write_text(json.dumps(cfg, indent=2), encoding="utf-8", newline="\n")
    for policy in POLICIES:
        for opp in OPPONENTS:
            (root / policy / opp).mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        while batch := jobs(root):
            batch.sort(key=lambda j: (-len(j[-1]), -j[-1][0][0].count("R")))
            total = sum(len(j[-1]) for j in batch)
            done = 0
            print(f"{total} pending deals", flush=True)
            for future in as_completed([pool.submit(chunk, j) for j in batch]):
                done += future.result()
                if done % 40 == 0 or done == total:
                    print(f"{done}/{total} in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        pilot()
    else:
        run(args.output, args.workers)
