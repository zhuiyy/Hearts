"""Offline audit of the V1.5 vs Win7 fixed panel. No registered strategy changes."""

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import json
from random import Random

from hearts.core.deal import Deal
from hearts.core.passing import Pass
from hearts.core.play import Play
from hearts.core.player import Player, PlayerState
from hearts.strategies.rubis_v1.memory import CARDS, CARD_INDEX, DealMemory
from hearts.strategies.rubis_v1.sampling import sample_allocations
from hearts.strategies.rubis_v1_5.API import RubisV15
from hearts.strategies.rubis_v1_5.playing import world
from hearts.strategies.rubis_v1_5.vs_win7 import FIXED, PARAMETERS, ROOT, SEED, configuration
from hearts.strategies.rubis_v1_5.win7_report import matches
from hearts.evaluation.experiments.archive import matches_snapshot
from hearts.evaluation.experiments.e05 import collect as e05
from hearts.evaluation.experiments.e05.analysis import RULES, estimate, replay, validate_match
from hearts.strategies.win7.API import Win7Strategy

OUT = ROOT / "moon_audit"
POINTS = tuple(RULES.scoring.points(c) for c in CARDS)


@dataclass
class Case:
    block: int
    layout: str
    rotation: int
    seats: str
    row: dict

    @property
    def key(self):
        return f"{self.block}-{self.row['number']:02}-{self.layout}-{self.rotation}"

    @property
    def win7_moon(self):
        i = self.row["moon"]
        return i is not None and self.seats[i] == "W"


def panel():
    stored = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if not matches_snapshot(stored, json.loads(json.dumps(configuration()))):
        raise ValueError("panel configuration or source hashes differ")
    for b in range(1, 5):
        games = matches(ROOT, b, True)
        rng = Random(e05.stream_seed(SEED, b, "deck"))
        decks = [rng.getrandbits(64) for _ in range(max(len(m["deals"]) for m in games))]
        for m in games:
            validate_match(m, decks, FIXED)
            if m["seats"] != e05.seats(m["layout"], m["rotation"]):
                raise ValueError("seat mismatch")
            for row in m["deals"][:FIXED]:
                yield Case(b, m["layout"], m["rotation"], m["seats"], row)


def prepare(case):
    row = case.row
    agents = [Win7Strategy() if kind == "W" else RubisV15(
        seed=e05.stream_seed(SEED, case.block, row["number"], i, "play", case.rotation),
        **PARAMETERS) for i, kind in enumerate(case.seats)]
    deal = Deal([Player(PlayerState(i), a) for i, a in enumerate(agents)], RULES,
                row["seed"], row["number"])
    deal.deal_cards()
    if row["passes"]:
        Pass.execute(deal.state, RULES, [tuple(CARDS[c] for c in p) for p in row["passes"]])
    deal.start_play()
    return deal


def moves(case):
    for t, (lead, *cards, winner) in enumerate(case.row["tricks"]):
        for pos, c in enumerate(cards):
            yield 4*t+pos, (lead+pos) % 4, c


def advance(agent, obs):
    """Advance the original V1.5 random stream without spending time scoring a fixed prefix."""
    agent.memory.update(obs)
    if len(obs.legal_cards) == 1:
        return
    owners = sample_allocations(agent.memory, obs.seat, agent.playing.samples, agent._rng)
    if len(obs.public.tricks[-1].plays) < 3:
        for row in owners[:agent.playing.rollouts]:
            world(obs, row, agent._rng)


def verify(case):
    """Check all original decisions and the skip-ahead state at every Rubis move."""
    deal = prepare(case)
    mirror = prepare(case)
    for step, seat, card in moves(case):
        agent = deal.players[seat].strategy
        obs = deal.get_observation(seat)
        if agent.choose_play(obs) != CARDS[card]:
            raise ValueError((case.key, step, "original choice not reproduced"))
        if case.seats[seat] == "R":
            copy = mirror.players[seat].strategy
            advance(copy, obs)
            if agent._rng.getstate() != copy._rng.getstate() or vars(agent.memory) != vars(copy.memory):
                raise ValueError((case.key, step, "prefix mismatch"))
        Play.execute(deal.state, RULES, seat, CARDS[card])
    deal.settle()
    if json.loads(json.dumps(e05.record(deal.history))) != case.row:
        raise ValueError("mismatched history")
    return case.key


def card(c):
    return "♣♦♥♠"[c//13] + "2 3 4 5 6 7 8 9 10 J Q K A".split()[c%13]


def block(obs, memory, target, candidate):
    """A sufficient proof from the acting seat's view, independent of the hidden hands."""
    plays = [(p.seat, CARD_INDEX[p.card]) for p in obs.public.tricks[-1].plays]
    plays.append((obs.seat, candidate))
    lead = plays[0][1]//13
    high_seat, high = max((p for p in plays if p[1]//13 == lead), key=lambda p: p[1])
    cost = sum(POINTS[c] for _, c in plays)
    if high_seat == target or not cost:
        return None
    if not any(s == target for s, _ in plays):
        if any(memory.possible_owners[c] & (1 << target)
               for c in range(high+1, (lead+1)*13)):
            return None
    # Cost counts only points already on the table, before the remaining replies.
    return 0 if high_seat != obs.seat else cost


def inspect(case):
    deal = prepare(case)
    memories = [DealMemory() for _ in range(4)]
    scores = Counter()
    hearts = 0
    pig = False
    decisions = []
    wins = []
    disabled = Win7Strategy(human_offsets=())
    for step, seat, c in moves(case):
        t, pos = divmod(step, 4)
        lead, *cards, winner = case.row["tricks"][t]
        pts = sum(POINTS[k] for k in cards)
        obs = deal.get_observation(seat)
        legal = sorted(CARD_INDEX[x] for x in obs.legal_cards)
        target = next(iter(scores)) if len(scores) == 1 else None
        if case.seats[seat] == "W":
            if deal.players[seat].strategy.choose_play(obs) != CARDS[c]:
                raise ValueError((case.key, step, "Win7 mismatch"))
            if seat == case.row["moon"]:
                if disabled.choose_play(obs) != CARDS[c]:
                    raise ValueError("shooter's action depended on human_only")
                if seat == winner and pts:
                    top = max((x for x in cards[:pos] if x//13 == cards[0]//13), default=-1)
                    can_duck = any(x < top for x in legal)
                    wins.append(dict(t=t+1, points=pts, pos=pos, c=c, n=len(legal), duck=can_duck))
        else:
            memory = memories[seat]
            memory.update(obs)
            if target is not None and seat != target and scores[target] < 26 and len(legal) > 1:
                proof = {x: block(obs, memory, target, x) for x in legal}
                options = {x: v for x, v in proof.items() if v is not None}
                decisions.append(dict(step=step, seat=seat, c=c, target=target, collected=scores[target],
                                      alert=hearts >= 4 or (pig and hearts >= 1),
                                      legal=legal, options=options))
        Play.execute(deal.state, RULES, seat, CARDS[c])
        if pos == 3:
            if deal.state.tricks[t].winner != winner:
                raise ValueError("winner mismatch")
            if pts:
                scores[winner] += pts
                hearts += sum(26 <= n < 39 for n in cards)
                pig |= 49 in cards
    result = deal.settle()
    if result.moon_shooter != case.row["moon"] or list(result.score_deltas) != case.row["scores"]:
        raise ValueError("score mismatch")
    return decisions, wins


def choice(ds, cautious):
    """Earliest provable split, optionally waiting for a queen plus heart or four hearts."""
    for d in ds:
        if cautious and not d["alert"]:
            continue
        if d["c"] not in d["options"] and any(v < 13 for v in d["options"].values()):
            return d


def branch(case, step, options):
    """Recompute the original decision, change one action, replay all downstream strategies."""
    deal = prepare(case)
    for index, seat, actual in moves(case):
        agent = deal.players[seat].strategy
        obs = deal.get_observation(seat)
        if index == step:
            if case.seats[seat] != "R" or agent.choose_play(obs) != CARDS[actual]:
                raise ValueError((case.key, step, "decision mismatch"))
            old = agent.last_scores[0]
            alt = next(v for v in agent.last_scores if CARD_INDEX[v.card] in options)
            break
        if case.seats[seat] == "R":
            advance(agent, obs)
        Play.execute(deal.state, RULES, seat, CARDS[actual])
    Play.execute(deal.state, RULES, seat, alt.card)
    deal.run()
    row = e05.record(deal.history)
    lead, *cards, winner = row["tricks"][step//4]
    return dict(case=case.key, step=step, seat=seat, before=actual, after=CARD_INDEX[alt.card],
                loss=old.loss, alt_loss=alt.loss, winner=winner, cost=sum(POINTS[c] for c in cards),
                scores=list(row["scores"]), moon=row["moon"], continuation=row["tricks"][step//4:])


def probes(data):
    """Offline first-branch comparisons. Never use the final outcome to choose a card."""
    for case, ds, _ in data:
        for label, flag in (("early", False), ("alert", True)):
            d = choice(ds, flag)
            if d:
                options = tuple(c for c, v in d["options"].items() if v < 13)
                yield label, case, d["step"], options


def calculate(task):
    case, step, options, folder = task
    path = folder / f"{case.key}-{step}-{'_'.join(map(str, options))}.json"
    if not path.exists():
        item = branch(case, step, options)
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(item), encoding="utf-8")
        tmp.replace(path)
    return json.loads(path.read_text(encoding="utf-8"))


def compare(data, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = list(probes(data))
    unique = {(c.key, i, opts): (c, i, opts, OUT) for label, c, i, opts in tasks}
    rows = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, r in zip(unique, pool.map(calculate, unique.values()), strict=True):
            if r["moon"] is not None:
                raise ValueError("promised split failed")
            rows[key] = r
            if len(rows) % 10 == 0:
                print(len(rows), "/", len(unique), flush=True)
    out = [dict(arm=label, **rows[c.key, i, opts]) for label, c, i, opts in tasks]
    (OUT / "branches.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def hindsight(data, workers):
    """After first points, test every legal single substitution in every Win7 moon."""
    folder = OUT / "hindsight"
    folder.mkdir(parents=True, exist_ok=True)
    tasks = [(case, d["step"], (x,), folder)
             for case, ds, _ in data if case.win7_moon
             for d in ds for x in d["legal"] if x != d["c"]]
    tasks.sort(key=lambda a: a[1])
    with ProcessPoolExecutor(workers) as pool:
        rows = []
        for row in pool.map(calculate, tasks):
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), "/", len(tasks), flush=True)
    (OUT / "hindsight.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def before_first(case):
    """Search backwards until the latest rescuing decision including the first scoring trick."""
    stop = next(t for t, (_, *cards, _) in enumerate(case.row["tricks"], 1)
                if any(POINTS[i] for i in cards))
    deal = prepare(case)
    tasks = []
    for step, seat, c in moves(case):
        if step >= 4*stop:
            break
        if case.seats[seat] == "R":
            other = sorted(CARD_INDEX[x] for x in deal.get_observation(seat).legal_cards if x != CARDS[c])
            if other:
                tasks.append((step, other))
        Play.execute(deal.state, RULES, seat, CARDS[c])
    rows = []
    for step, options in reversed(tasks):
        trial = [calculate((case, step, (x,), OUT / "hindsight")) for x in options]
        rows.extend(trial)
        if any(r["moon"] is None for r in trial):
            break
    return rows


def extend(cases, workers):
    finished = json.loads((OUT / "hindsight.json").read_text(encoding="utf-8"))
    saved = {v["case"] for v in finished if v["moon"] is None}
    pending = [c for c in cases if c.win7_moon and c.key not in saved]
    with ProcessPoolExecutor(workers) as pool:
        out = []
        for c, rows in zip(pending, pool.map(before_first, pending), strict=True):
            print("earlier", c.key, len(rows), flush=True)
            out.extend(rows)
    (OUT / "earlier.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def check_row(c, r):
    t, pos = divmod(r["step"], 4)
    old, new = c.row["tricks"][t], r["continuation"][0]
    if (len(r["continuation"]) != 13-t or old[:pos+1] != new[:pos+1] or
            old[pos+1] != r["before"] or new[pos+1] != r["after"] or r["before"] == r["after"]
            or (old[0]+pos) % 4 != r["seat"] or c.seats[r["seat"]] != "R"):
        raise ValueError("invalid fork in " + c.key)
    replay(dict(c.row, tricks=c.row["tricks"][:t]+r["continuation"], scores=r["scores"], moon=r["moon"]))


def turn(r):
    return f"{r['step']//4+1} 墩 · 座 {r['seat']} · {card(r['before'])} → {card(r['after'])}"


def trick_line(trick):
    lead, *cards, winner = trick
    pts = sum(POINTS[x] for x in cards)
    return f"{lead} 领　" + " ".join(map(card, cards)) + f"　{winner} 收 {pts} 分"


def write_cases(data, later, earlier):
    index = ["# Win7 射月的 30 局牌谱", "",
             "[研究记录](2026-12-25-win7-moon.md) · [V1.6 设计草案](../../hearts/strategies/rubis_v1_6/Design.md)", "",
             "编号按牌序组、该组第几副、初始布局和轮换量排列。实际座位从 0 到 3，W 为 Win7，R 为 Rubis V1.5。"
             "首分列为首次有分墩，末尾连赢含无分墩。点编号可查看原局和改牌后的牌谱。", "",
             "可确定破月列只用行动者当时的信息，列出所有满足充分条件的墩。"
             "最后有效改牌列使用完整牌局回放，从最后一步往前查。若同一步有多张有效牌，列出行动者终局吃分最少的一张。"
             "这两列回答不同问题。改后分为行动者整副结算分，原局为 0。", "",
             "| 编号 | 座次 | 射月座 | 首分 | 末尾连赢 | 可确定破月 | 最后有效改牌（事后） | 改后分 |",
             "| --- | --- | ---: | ---: | ---: | --- | --- | ---: |"]
    details = []
    for c, ds, wins in data:
        if not c.win7_moon:
            continue
        first = wins[0]["t"]
        original = c.row["tricks"]
        streak = 0
        for tr in reversed(original):
            if tr[-1] != c.row["moon"]:
                break
            streak += 1
        proofs = [d for d in ds if d["options"]]
        steps = sorted({1+d["step"]//4 for d in proofs})
        available = "、".join(map(str, steps)) or "—"
        rows = later[c.key] + earlier[c.key]
        saves = [r for r in rows if r["moon"] is None]
        best = max(saves, key=lambda r: (r["step"], -r["scores"][r["seat"]]), default=None)
        link = f"case-{c.key.lower()}"
        index.append(f"| [{c.key}](#{link}) | {c.seats} | {c.row['moon']} | {first} | {streak} | "
                     f"{available} | " + (f"{turn(best)} | {best['scores'][best['seat']]} |" if best else "未找到 | — |"))
        details += ["", f"## Case {c.key}", "",
                    f"座次 {c.seats}，座 {c.row['moon']} 射月。首分结算后测试 {len(later[c.key])} 种改法，"
                    f"{sum(r['moon'] is None for r in later[c.key])} 种成功。"
                    + (f"向前再测试 {len(earlier[c.key])} 种。" if earlier[c.key] else ""), ""]
        for d in proofs:
            cards = "、".join(map(card, d["options"]))
            details.append(f"- 第 {1+d['step']//4} 墩，座 {d['seat']} 行动前已有一家独得 {d['collected']} 分。"
                           f"实出 {card(d['c'])}，可确定破月的牌有 {cards}。")
        if not proofs:
            details.append("首分结算后未发现满足本次充分条件的确定破月动作。")
        if best:
            details += ["", f"最后有效改牌为第 {turn(best)}，改后四座结算分依次为 {best['scores']}。"]
        else:
            details += ["", "固定传牌与随机流，所有 Rubis 单步替换均未打断射月。"]
        details += ["", "| 墩 | 原局 | 改牌后 |", "| ---: | --- | --- |"]
        for i, tr in enumerate(original):
            alt = "同左"
            if best and i >= best["step"]//4:
                alt = trick_line(best["continuation"][i-best["step"]//4])
            details.append(f"| {i+1} | {trick_line(tr)} | {alt if best else '—'} |")
    (Path(__file__).parent / "win7-moon-cases.md").write_text("\n".join(index+details)+"\n", encoding="utf-8")


def report(data):
    by_id = {c.key: c for c, _, _ in data}
    later, earlier = defaultdict(list), defaultdict(list)
    for file, group in (("hindsight", later), ("earlier", earlier)):
        for r in json.loads((OUT / f"{file}.json").read_text(encoding="utf-8")):
            check_row(by_id[r["case"]], r)
            group[r["case"]].append(r)
    shooters = [(c, ds, wins) for c, ds, wins in data if c.win7_moon]
    for c, ds, wins in shooters:
        actions = {(d["step"], x) for d in ds for x in d["legal"] if x != d["c"]}
        if actions != {(r["step"], r["after"]) for r in later[c.key]}:
            raise ValueError("missing alternatives in " + c.key)
        for d in ds:
            for x in d["options"]:
                r = next(r for r in later[c.key] if (r["step"], r["after"]) == (d["step"], x))
                if r["moon"] is not None or not r["cost"] or r["winner"] == d["target"]:
                    raise ValueError("invalid split proof")
    print("Win7 moons, unique decks, split proofs (deals), winner position/duck option",
          len(shooters), len({c.row["seed"] for c, _, _ in shooters}),
          sum(any(d["options"] for d in ds) for _, ds, _ in shooters),
          Counter((w["pos"], w["duck"]) for _, _, ws in shooters for w in ws))
    branches = json.loads((OUT / "branches.json").read_text(encoding="utf-8"))
    changes = []
    decisions_by_id = {c.key: ds for c, ds, _ in data}
    for r, (arm, c, i, opts) in zip(branches, probes(data), strict=True):
        if (arm, c.key, i) != (r["arm"], r["case"], r["step"]) or r["after"] not in opts:
            raise ValueError("unexpected branch")
        check_row(c, r)
        d = next(x for x in decisions_by_id[c.key] if x["step"] == i)
        if r["moon"] is not None or not r["cost"] or r["winner"] == d["target"]:
            raise ValueError("failed to split")
        original = c.row["moon"]
        paid = r["scores"][r["seat"]] - c.row["scores"][r["seat"]]
        gain = (sum(r["scores"])-sum(c.row["scores"])-4*paid)/3
        changes.append(dict(case=c.key, arm=arm, target=c.seats[d["target"]], points=d["collected"],
                            shooter="none" if original is None else c.seats[original], action=turn(r),
                            original=c.row["scores"][r["seat"]], final=r["scores"][r["seat"]],
                            delta=paid, relative_gain=gain))
    for arm in ("early", "alert"):
        for target in ("W", "R", "all"):
            selection = [r for r in changes if r["arm"] == arm and target in (r["target"], "all")]
            gain = Counter()
            for r in selection:
                c = by_id[r["case"]]
                gain[c.block, c.row["number"]] += r["relative_gain"]
            x = [gain[b, n]/16 for b in range(1, 5) for n in range(1, FIXED+1)]
            print(arm, target, Counter(r["shooter"] for r in selection),
                  sum(r["delta"] for r in selection), estimate(x, [i % 4 for i in range(len(x))]))
    with (Path(__file__).parent / "win7-moon-interventions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=changes[0].keys())
        writer.writeheader()
        writer.writerows(changes)
    write_cases(data, later, earlier)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--hindsight", action="store_true")
    parser.add_argument("--earlier", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if not any((args.verify, args.compare, args.hindsight, args.earlier, args.report)):
        parser.error("choose at least one of --verify --compare --hindsight --earlier --report")
    cases = list(panel())
    if args.hindsight:
        hindsight([(c, *inspect(c)) for c in cases if c.win7_moon], args.workers)
    if args.earlier:
        extend(cases, args.workers)
    if args.compare:
        compare([(c, *inspect(c)) for c in cases], args.workers)
    if args.verify:
        with ProcessPoolExecutor(args.workers) as pool:
            for key in pool.map(verify, [c for c in cases if c.win7_moon]):
                print("verified", key, flush=True)
    if args.report:
        report([(c, *inspect(c)) for c in cases])


if __name__ == "__main__":
    main()
