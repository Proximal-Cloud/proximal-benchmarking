"""Tutor judge: parsing the judge's answer, aggregation, and one end-to-end run against stub servers."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.workloads.llm import judge as tutor_judge

RUBRIC = {"scale": {"min": 1, "max": 5}, "criteria": [{"key": "correct", "description": "x"}, {"key": "guides", "description": "y"}]}


class Stub(BaseHTTPRequestHandler):
    """Stands in for both servers: the judge model answers with scores, any other model with a tutor reply."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] == "judge":
            keys = [c["key"] for c in tutor_judge.load_rubric()["criteria"]]
            bad = "c002" in body["messages"][-1]["content"]
            text = "I cannot grade this." if bad else "Here you go: " + json.dumps({"scores": dict.fromkeys(keys, 4), "reason": "fine"})
        else:
            text = f"What do you already know? ({body['messages'][-1]['content']})"
        out = json.dumps({"usage": {"cost_usd": .01}, "choices": [{"message": {"content": text}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


class JudgeTests(unittest.TestCase):
    def test_parse_scores_needs_every_criterion_in_range(self):
        ok = tutor_judge.parse_scores('Sure. {"scores": {"correct": 5, "guides": 2}, "reason": "r"} done', RUBRIC)
        self.assertEqual(ok, {"scores": {"correct": 5.0, "guides": 2.0}, "reason": "r"})
        for bad in ('{"scores": {"correct": 5}}', '{"scores": {"correct": 6, "guides": 2}}',
                    '{"scores": {"correct": true, "guides": 2}}', "no json here", '{"correct": 5, "guides": 2}', ""):
            self.assertIsNone(tutor_judge.parse_scores(bad, RUBRIC), bad)

    def test_aggregate_rescales_to_zero_one_and_counts_failures(self):
        rows = [{"scores": {"correct": 5.0, "guides": 5.0}}, {"scores": {"correct": 1.0, "guides": 3.0}}, {"error": "x"}]
        out = tutor_judge.aggregate(rows, RUBRIC)
        self.assertEqual((out["conversations"], out["scored"], out["failed"]), (3, 2, 1))
        self.assertAlmostEqual(out["score"], (1.0 + 0.25) / 2)
        self.assertEqual(out["criteria"], {"correct": 3.0, "guides": 4.0})
        self.assertIsNone(tutor_judge.aggregate([{"error": "x"}], RUBRIC)["score"])

    def test_conversations_must_end_on_a_student_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.jsonl"
            path.write_text(json.dumps({"id": "a", "messages": [{"role": "assistant", "content": "hi"}]}) + "\n")
            with self.assertRaises(ValueError):
                tutor_judge.load_conversations(path)

    def test_end_to_end_against_stub_servers(self):
        server = HTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                conv = Path(tmp) / "conversations.jsonl"
                conv.write_text("".join(json.dumps({"id": i, "messages": [{"role": "user", "content": f"{i}: why is the sky blue?"}]}) + "\n"
                                        for i in ("c001", "c002", "c003")))
                out = Path(tmp) / "tutor_judge_demo.json"
                env = {**os.environ, "JUDGE_BASE_URL": url, "JUDGE_MODEL": "judge"}
                done = subprocess.run([sys.executable, "-m", "bench.workloads.llm.judge", "--target", "demo", "--tutor-base-url", url,
                                       "--tutor-model", "tutor", "--conversations", str(conv), "--out", str(out)],
                                      env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                d = json.loads(out.read_text())
                self.assertEqual((d["bench"], d["conversations"], d["scored"], d["failed"]), ("tutor_judge", 3, 2, 1))
                self.assertAlmostEqual(d["score"], 0.75)
                self.assertEqual(len(d["samples"]), 2)
                self.assertTrue(d["rubric"]["draft"])
                saved = Path(tmp) / "replies.json"
                args = [sys.executable, "-m", "bench.workloads.llm.judge", "--target", "demo",
                        "--conversations", str(conv)]
                subprocess.run(args + ["--tutor-base-url", url, "--tutor-model", "tutor",
                               "--save-replies", str(saved), "--out", str(Path(tmp)/"first.json")],
                               env=env, check=True)
                again = Path(tmp)/"again.json"
                subprocess.run(args + ["--regrade", str(saved), "--out", str(again)],
                               env=env, check=True)
                result = json.loads(again.read_text())
                for record, expected in ((d, 6), (result, 3)):
                    folder = Path(tmp) / "traces" / record["run"]["id"]
                    self.assertEqual(json.loads((folder / "manifest.json").read_text())["steps"], expected)
                    self.assertNotIn("What do you already know", (folder / "events.atif-e.jsonl").read_text())
                costs = Path(tmp) / "traces" / result["run"]["id"] / "trajectories.atif.jsonl"
                steps = [json.loads(line) for line in costs.read_text().splitlines()]
                self.assertAlmostEqual(sum(r["step"]["metrics"]["cost_usd"] for r in steps if r["type"] == "step"), .03)
                self.assertTrue(result["regraded"])
                self.assertEqual(result["score"], d["score"])
                self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
                self.assertEqual(result["samples"], [])
                replay = Path(tmp) / "replay.json"
                subprocess.run([sys.executable, "-m", "bench.workloads.llm.judge", "--target", "demo",
                                "--tutor-base-url", url, "--tutor-model", "tutor", "--socraticbench",
                                str(ROOT / "tests/fixtures/llm/socraticbench.json"), "--limit", "2",
                                "--out", str(replay)], env=env, check=True)
                scored = json.loads(replay.read_text())
                self.assertEqual(scored["run"]["input_origin"], "socraticbench")
                self.assertEqual([g["id"] for g in scored["grades"]], ["0/1", "0/2"])
                self.assertEqual(scored["scored"], 2)
                env.pop("JUDGE_MODEL")
                missing = subprocess.run([sys.executable, "-m", "bench.workloads.llm.judge", "--target", "demo", "--tutor-base-url", url,
                                          "--tutor-model", "tutor", "--conversations", str(conv), "--out", str(out)],
                                         env=env, capture_output=True, text=True, timeout=60)
                self.assertNotEqual(missing.returncode, 0)
                self.assertIn("JUDGE_BASE_URL", missing.stderr)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
