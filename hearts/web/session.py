"""Bridge the synchronous evaluation engine to asynchronous human decisions.

All observations are retained on the server. Active human sessions expose only
the human's actual observation, even if the client requests another perspective.
"""

from __future__ import annotations

import copy
import json
import secrets
import threading
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from hearts.core.card import Card
from hearts.core.observation import PrivateObservation, PublicState
from hearts.core.results import SettlementChoice
from hearts.evaluation.evaluation import Evaluation, EvaluationConfig, EvaluationMode, StrategySpec
from hearts.strategies import STRATEGY_LABELS, TABLE_FREE_STRATEGIES, V15_TABLE_STRATEGIES, strategy_factory
from hearts.strategies.human import HumanStrategy


RESULTS = Path(__file__).parent / "results"
LABELS = {"human": "Human", **STRATEGY_LABELS, "learner": "老衲"}


def catalog() -> list[dict]:
    path = Path(__file__).parents[1] / "strategies/rubis_v1/results/e01_seed42/summary_001000000"
    import importlib.util
    numpy_available = importlib.util.find_spec("numpy") is not None
    learner_available = numpy_available and (Path(__file__).parents[1] / "strategies/learner/weights.npz").is_file()
    available = numpy_available and all(
        (path / filename).is_file() for filename in ("passing_hand_risk.npz", "playing_hand_risk.npz")
    )
    frozen = Path(__file__).parents[1] / "strategies/rubis_v1_5/frozen"
    v15_available = available and all((frozen / filename).is_file() for filename in
                                      ("passing_hand_risk.npz", "playing_hand_risk.npz", "provenance.json"))
    return [{"id": key, "name": name,
             "available": (learner_available if key == "learner" else
                           v15_available if key in V15_TABLE_STRATEGIES else
                           key == "human" or key in TABLE_FREE_STRATEGIES or available)}
            for key, name in LABELS.items()]


def card_code(card: Card) -> str:
    return "CDHS"[('clubs', 'diamonds', 'hearts', 'spades').index(card.suit.value)] + str(card.rank)


def private_data(obs: PrivateObservation) -> dict:
    return {"seat": obs.seat, "hand": [card_code(card) for card in obs.hand],
            "legal": [card_code(card) for card in obs.legal_cards],
            "passes": [{"deal_number": p.deal_number, "sender": p.sender, "receiver": p.receiver,
                        "cards": [card_code(c) for c in p.cards]} for p in obs.pass_history]}


def state_data(public: PublicState, observations: tuple[PrivateObservation, ...]) -> dict:
    points = [0] * 4
    tricks = []
    for trick in public.tricks:
        value = sum(public.ruleset.scoring.points(play.card) for play in trick.plays)
        if trick.winner is not None:
            points[trick.winner] += value
        tricks.append({"leader": trick.leader, "winner": trick.winner, "points": value,
                       "plays": [{"seat": p.seat, "card": card_code(p.card)} for p in trick.plays]})
    result = asdict(public.deal_result) if public.deal_result else None
    return {"phase": public.phase.value, "deal_number": public.deal_number,
            "current_seat": public.current_seat, "pass_direction": public.pass_direction.value,
            "scores": [s + (result["score_deltas"][i] if result else 0) for i, s in enumerate(public.scores)],
            "deal_points": points, "tricks": tricks, "result": result,
            "hearts_broken": bool(public.tricks and public.ruleset.play_context(public.tricks).hearts_broken),
            "counts": [len(o.hand) for o in observations], "private": [private_data(o) for o in observations]}


class Cancelled(Exception):
    pass


class Session:
    seats = (0, 1, 2, 3)

    def __init__(self, config: dict, results: Path = RESULTS):
        self.id = uuid4().hex
        self.created = datetime.now(timezone.utc).isoformat()
        self.mode = EvaluationMode(config.get("mode", "fixed_deals"))
        self.count = config.get("count", 1)
        self.roles = config.get("strategies")
        if type(self.count) is not int or not 1 <= self.count <= 100:
            raise ValueError("对局数量须为 1–100 的整数")
        if not isinstance(self.roles, list) or len(self.roles) != 4 or any(
            not isinstance(role, str) or role not in LABELS for role in self.roles
        ) or self.roles.count("human") > 1:
            raise ValueError("请选择四个策略，且最多一个 Human")
        available = {item["id"] for item in catalog() if item["available"]}
        if not set(self.roles) <= available:
            raise ValueError("所选策略不可用，请检查策略依赖及风险表")
        self.seed = config.get("seed")
        if self.seed is None:
            self.seed = secrets.randbits(53)
        if type(self.seed) is not int or not 0 <= self.seed < 2**53:
            raise ValueError("Seed 须为 0 至 2^53−1 的整数")
        self.human_slot = self.roles.index("human") if "human" in self.roles else None
        self.results = results
        self.condition = threading.Condition()
        self.events: list[dict] = []
        self.decisions: list[dict] = []
        self.status = "running"
        self.error = None
        self.pending = None
        self.answer = None
        self.cancelled = False
        self.trial = 0
        self.slots = list(range(4))
        self.latest = None
        self.summary = None
        self.thread = threading.Thread(target=self.run, name=f"hearts-{self.id[:8]}", daemon=True)

    def start(self):
        self.thread.start()

    def _check(self):
        if self.cancelled:
            raise Cancelled()

    def _emit(self, kind: str, **fields):
        self.events.append({"seq": len(self.events) + 1, "kind": kind, "trial": self.trial,
                            "slots": self.slots[:], **fields})
        self.condition.notify_all()

    def on_trial_start(self, trial, total, mode):
        with self.condition:
            self._check()
            self.trial = trial
            self.slots = [(seat - (trial - 1)) % 4 for seat in range(4)]
            self.latest = None
            self._emit("trial_start")

    def on_state(self, public, observations):
        with self.condition:
            self._check()
            self.latest = state_data(public, observations)
            self._emit("state", state=self.latest)

    def on_trial_end(self, scores, rankings, winners, deal_count):
        with self.condition:
            self._check()
            self._emit("trial_end", scores=scores, rankings=rankings, winners=winners, deal_count=deal_count)

    def request(self, kind: str, obs: PrivateObservation):
        with self.condition:
            self._check()
            if kind == "pass":
                choices, count = obs.hand, obs.public.ruleset.passing.pass_count
            elif kind == "play":
                choices, count = obs.legal_cards, 1
            else:
                choices, count = tuple(SettlementChoice), 1
            codes = [c.value if isinstance(c, SettlementChoice) else card_code(c) for c in choices]
            request = {"id": uuid4().hex, "kind": kind, "seat": obs.seat, "choices": codes, "count": count}
            self.pending = request
            self.answer = None
            start = time.monotonic()
            self._emit("request", request=request)
            self.condition.wait_for(lambda: self.answer is not None or self.cancelled)
            self._check()
            answer = self.answer
            self.decisions.append({"trial": self.trial, "state_seq": len(self.events),
                                   "request": request, "observation": private_data(obs),
                                   "selected": answer, "decision_seconds": round(time.monotonic() - start, 4),
                                   "recorded_at": datetime.now(timezone.utc).isoformat()})
            self.pending = None
            self.answer = None
            selected = tuple(choices[codes.index(value)] for value in answer)
            return selected if kind == "pass" else selected[0]

    def submit(self, request_id, selected):
        with self.condition:
            request = self.pending
            if self.status != "running" or self.cancelled or not request or self.answer is not None or request["id"] != request_id:
                raise ValueError("操作已经失效，请等待下一次选择")
            if not isinstance(selected, list) or len(selected) != request["count"] or any(
                not isinstance(c, str) or c not in request["choices"] for c in selected
            ) or len(set(selected)) != len(selected):
                raise ValueError("请选择规定数量的合法选项")
            self.answer = selected[:]
            self.condition.notify_all()

    def cancel(self):
        with self.condition:
            if self.status == "running":
                self.cancelled = True
                self.condition.notify_all()

    def meta(self, reveal=False):
        data = {"id": self.id, "created": self.created, "mode": self.mode.value, "count": self.count,
                "strategies": self.roles, "human_slot": self.human_slot, "status": self.status, "error": self.error}
        if reveal:
            data["seed"] = self.seed
        return data

    def updates(self, after: int, view: str = "god") -> dict:
        with self.condition:
            active_human = self.human_slot is not None and self.status == "running"
            if view not in ("god", "human", "0", "1", "2", "3"):
                raise ValueError("无效视角")
            if active_human:
                view = "human"
            # Limit each response; clients can fetch subsequent batches without loss.
            events = []
            for event in self.events[max(0, after):max(0, after) + 300]:
                item = copy.deepcopy(event)
                selected = item["slots"].index(self.human_slot) if view == "human" and self.human_slot is not None else (
                    int(view) if view.isdigit() else None)
                if "state" in item and selected is not None:
                    item["state"]["private"] = [p for p in item["state"]["private"] if p["seat"] == selected]
                if "request" in item and selected is not None and item["request"]["seat"] != selected:
                    item.pop("request")
                events.append(item)
            reveal = self.status != "running"
            return {"meta": self.meta(reveal), "events": events, "view": view,
                    "total": len(self.events), "summary": self.summary if reveal else None}

    def run(self):
        status = "completed"
        try:
            specs = tuple(StrategySpec(LABELS[role], (lambda seed: HumanStrategy(self.request, seed))
                                       if role == "human" else strategy_factory(role)) for role in self.roles)
            result = Evaluation(EvaluationConfig(self.mode, self.count, specs, self.seed, save_history=True)).run(self)
            self.summary = asdict(result)
        except Cancelled:
            status = "cancelled"
        except Exception as error:
            traceback.print_exc()
            status = "error"
            self.error = str(error)
        with self.condition:
            if self.cancelled and status == "completed":
                status = "cancelled"
            self.pending = None
            self.status = status
            self._emit("end", status=status)
            payload = {"schema_version": 1, "meta": self.meta(True), "events": self.events,
                       "decisions": self.decisions, "summary": self.summary}
            try:
                self.results.mkdir(parents=True, exist_ok=True)
                path = self.results / f"{self.id}.json"
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
                temp.replace(path)
            except OSError as error:
                self.error = f"记录保存失败: {error}"
                traceback.print_exc()


class Sessions:
    def __init__(self, results: Path = RESULTS):
        self.results = results
        self.lock = threading.Lock()
        self.sessions: dict[str, Session] = {}

    def create(self, config):
        session = Session(config, self.results)
        with self.lock:
            for old in self.sessions.values():
                old.cancel()
            self.sessions[session.id] = session
            session.start()
        return session

    def replay(self, identifier):
        return json.loads((self.results / f"{identifier}.json").read_text(encoding="utf-8"))

    def replays(self):
        records = []
        for path in sorted(self.results.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                records.append({**data["meta"], "frames": len(data["events"]), "decisions": len(data["decisions"])})
            except (OSError, ValueError, KeyError):
                continue
        return records
