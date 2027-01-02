"""Play, checkpoint and independently replay one E07 trial."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from hearts.core.card import Card, Suit
from hearts.core.deal import Deal
from hearts.core.player import Player, PlayerState
from hearts.core.results import SettlementChoice
from hearts.core.rules import RuleSet
from hearts.strategies import strategy_factory
from hearts.strategies.rubis_v1.playing_risk import DEFAULT_DIRECTORY
from hearts.strategies.rubis_v1_5.API import DEFAULT_DIRECTORY as FROZEN

from ..paths import HEARTS
from .schedule import AGENTS, Job


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config(seed, pilot, stages):
    files = {HEARTS / "strategies/__init__.py", FROZEN / "provenance.json"}
    files.update((HEARTS / "core").glob("*.py"))
    for name in AGENTS:
        files.update((HEARTS / "strategies" / name).glob("*.py"))
    for folder in (DEFAULT_DIRECTORY, FROZEN):
        files.update(folder.glob("*_hand_risk.npz"))
    here = Path(__file__).resolve().parent
    files.update(here / x for x in ("benchmark.py", "records.py", "schedule.py", "collect.py",
                                    "analysis.py"))
    hashes = {}
    for file in sorted(files):
        data = file.read_bytes()
        if file.suffix == ".py":
            data = data.replace(b"\r\n", b"\n")
        hashes[file.relative_to(HEARTS).as_posix()] = sha256(data).hexdigest()
    plan = sha256(encode([asdict(j) for stage in stages for j in stage]).encode()).hexdigest()
    return dict(seed=seed, pilot=pilot, agents=AGENTS, rules=RuleSet.standard().to_dict(),
                schedule=plan, python=platform.python_version(), numpy=np.__version__,
                sources=hashes)


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.part")
    tmp.write_text(text + "\n", encoding="utf-8", newline="\n")
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1)


def play(job: Job):
    players = tuple(Player(PlayerState(i), strategy_factory(name)(seed=job.streams[i]))
                    for i, name in enumerate(job.names))
    deal = Deal(players, RuleSet.standard(), job.deck, job.number)
    deal.run()
    return asdict(deal.history)


def card(data):
    return Card(Suit(data["suit"]), data["rank"])


class Replay:
    def __init__(self, history, seat):
        self.passes = [p for p in history["passing"] if p["sender"] == seat]
        public = history["public"]
        self.plays = iter(p["card"] for t in public["tricks"] for p in t["plays"]
                          if p["seat"] == seat)
        self.choice = public["result"]["settlement_choice"]

    def choose_pass(self, obs):
        return tuple(map(card, self.passes[0]["cards"]))

    def choose_play(self, obs):
        return card(next(self.plays))

    def choose_settlement(self, obs):
        return SettlementChoice(self.choice)


def verify(job, history):
    players = tuple(Player(PlayerState(i), Replay(history, i)) for i in range(4))
    deal = Deal(players, RuleSet.standard(), job.deck, job.number)
    result = deal.run()
    if encode(asdict(deal.history)) != encode(history):
        raise ValueError(f"inconsistent history {job.key}")
    return result


def save(path, job, history):
    result = verify(job, history)
    payload = dict(job=asdict(job), history=history)
    payload["sha256"] = sha256(encode(payload).encode()).hexdigest()
    atomic(path, encode(payload))
    return result


def restore(path, job):
    payload = json.loads(path.read_text(encoding="utf-8"))
    digest = payload.pop("sha256")
    if (digest != sha256(encode(payload).encode()).hexdigest()
            or encode(payload["job"]) != encode(asdict(job))):
        raise ValueError(f"record or assignment changed: {path}")
    return verify(job, payload["history"])
