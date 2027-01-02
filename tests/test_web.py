import json
import tempfile
import time
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

from hearts.web.session import Session, Sessions, catalog
from hearts.web.__main__ import make_server


class WebSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.results = Path(self.temp.name)

    def wait(self, condition, timeout=15):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if condition():
                return
            time.sleep(.005)
        self.fail("timed out waiting for evaluation")

    def human(self, count=1):
        session = Session({"strategies": ["human", "random", "random", "random"],
                           "count": count, "seed": 42}, self.results)
        self.addCleanup(session.cancel)
        session.start()
        return session

    def test_human_actions_privacy_and_replay(self):
        session = self.human()
        self.wait(lambda: session.pending is not None)
        data = session.updates(0, "god")
        self.assertEqual(data["view"], "human")
        self.assertNotIn("seed", data["meta"])
        self.assertTrue(all(len(e["state"]["private"]) == 1 for e in data["events"] if "state" in e))
        self.assertEqual(session.updates(0, "2")["view"], "human")
        first = session.pending
        with self.assertRaises(ValueError):
            session.submit(first["id"], [first["choices"][0]] * 3)
        with self.assertRaises(ValueError):
            session.submit("old-id", first["choices"][:3])
        previous = None
        while session.status == "running":
            self.wait(lambda: session.status != "running" or (session.pending and session.pending["id"] != previous))
            if session.status != "running":
                break
            request = session.pending
            previous = request["id"]
            session.submit(previous, request["choices"][:request["count"]])
        session.thread.join(5)
        self.assertEqual(session.status, "completed", session.error)
        self.assertGreaterEqual(len(session.decisions), 14)
        record = json.loads((self.results / f"{session.id}.json").read_text(encoding="utf-8"))
        self.assertEqual(record["meta"]["seed"], 42)
        self.assertEqual(len(record["summary"]["trials"]), 1)
        states = [e["state"] for e in record["events"] if e["kind"] == "state"]
        self.assertEqual(len(states[0]["private"]), 4)
        self.assertEqual(len(states[-1]["tricks"]), 13)
        self.assertEqual(len({p["card"] for t in states[-1]["tricks"] for p in t["plays"]}), 52)
        self.assertEqual(len(Sessions(self.results).replays()), 1)
        self.assertEqual(len(session.updates(0, "god")["events"][1]["state"]["private"]), 4)

    def test_spectator_evaluation_rotation(self):
        session = Session({"strategies": ["random"] * 4, "count": 4, "seed": 9}, self.results)
        session.start()
        session.thread.join(15)
        self.assertEqual(session.status, "completed", session.error)
        starts = [e for e in session.events if e["kind"] == "trial_start"]
        self.assertEqual([e["slots"] for e in starts], [[0,1,2,3],[3,0,1,2],[2,3,0,1],[1,2,3,0]])
        # All four rotations share a deal seed, as defined by Evaluation.
        self.assertEqual(len({t["deal_seeds"] for t in session.summary["trials"]}), 1)
        self.assertTrue(all(len(e["state"]["private"]) == 1 for e in session.updates(0,"2")["events"] if "state" in e))

    def test_win7_without_research_dependencies(self):
        from unittest.mock import patch
        with patch("importlib.util.find_spec", return_value=None):
            session = Session({"strategies": ["win7"] * 4, "seed": 42}, self.results)
            session.run()
        self.assertEqual(session.status, "completed", session.error)
        self.assertEqual(len(session.summary["trials"]), 1)

    def test_first_to_100(self):
        session = Session({"strategies": ["random"] * 4, "mode": "first_to_100", "seed": 7}, self.results)
        session.start()
        session.thread.join(15)
        self.assertEqual(session.status, "completed", session.error)
        trial = session.summary["trials"][0]
        self.assertGreaterEqual(max(trial["scores"]), 100)
        self.assertEqual(len(trial["winners"]), trial["scores"].count(min(trial["scores"])))

    def test_cancel_waiting_player(self):
        session = self.human()
        self.wait(lambda: session.pending is not None)
        session.cancel()
        session.thread.join(5)
        self.assertEqual(session.status, "cancelled")
        self.assertTrue((self.results / f"{session.id}.json").exists())

    def test_http_routes(self):
        manager = Sessions(self.results)
        server = make_server(0, manager)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        opener = build_opener(ProxyHandler({}))
        url = f"http://127.0.0.1:{server.server_port}"

        def get(path):
            with opener.open(url + path, timeout=5) as response:
                return response.read()

        def post(path, body):
            request = Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with opener.open(request, timeout=5) as response:
                return json.loads(response.read())

        self.assertIn(b"Hearts", get("/"))
        self.assertIn(b"function advance", get("/app.js"))
        self.assertIn(b".playing-card", get("/style.css"))
        items = json.loads(get("/api/strategies"))
        self.assertEqual({item["id"] for item in items}, {
            "human", "random", "win7", "learner", "rubis_v1", "rubis_v1_5", "rubis_v1_6",
            "mad_rubis", "anti_moon_rubis", "moon", "greedy_rubis",
            "cypher",
        })
        self.assertEqual(items, catalog())
        meta = post("/api/sessions", {"strategies": ["human", "random", "random", "random"]})
        session = manager.sessions[meta["id"]]
        self.addCleanup(session.cancel)
        self.wait(lambda: session.pending is not None)
        path = f"/api/sessions/{session.id}"
        reply = json.loads(get(path + "/events?view=god"))
        self.assertEqual(reply["view"], "human")
        self.assertNotIn("seed", reply["meta"])
        with self.assertRaises(HTTPError) as context:
            post(path + "/action", {"id": session.pending["id"], "selected": []})
        self.assertEqual(context.exception.code, 400)
        post(path + "/cancel", {})
        session.thread.join(5)
        self.assertEqual(json.loads(get(f"/api/replays/{session.id}"))["meta"]["status"], "cancelled")

    @unittest.skipUnless(any(x["id"] == "rubis_v1" and x["available"] for x in catalog()), "Rubis tables missing")
    def test_real_rubis(self):
        session = Session({"strategies": ["rubis_v1", "random", "random", "random"], "seed": 11}, self.results)
        session.start()
        session.thread.join(45)
        self.assertEqual(session.status, "completed", session.error)

    @unittest.skipUnless(any(x["id"] == "cypher" and x["available"] for x in catalog()),
                         "Rubis tables missing")
    def test_cypher_deal_scores(self):
        session = Session({"strategies": ["cypher"] * 4, "seed": 42}, self.results)
        self.addCleanup(session.cancel)
        session.start()
        session.thread.join(60)
        self.assertEqual(session.status, "completed", session.error)
        trial, = session.summary["trials"]
        self.assertEqual(trial["deal_count"], 1)
        stats = session.summary["statistics"]
        self.assertEqual([s["name"] for s in stats], ["Cypher"] * 4)
        self.assertEqual([s["performance"]["total_score"] for s in stats], list(trial["scores"]))

    @unittest.skipUnless(any(x["id"] == "moon" and x["available"] for x in catalog()), "Rubis tables missing")
    def test_four_rubis_variants(self):
        roles = ["moon", "mad_rubis", "greedy_rubis", "anti_moon_rubis"]
        session = Session({"strategies": roles, "seed": 42}, self.results)
        session.start()
        session.thread.join(60)
        self.assertEqual(session.status, "completed", session.error)


if __name__ == "__main__":
    unittest.main()
