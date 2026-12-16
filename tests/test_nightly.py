"""Nightly run: the checks that raise an alert, one demo-engine run that posts to a stand-in alert
channel, and the run's place in the web app's index (listed as active, cancellable from the app)."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_tmp = Path(tempfile.mkdtemp(prefix="nightly-unit-"))
os.environ.setdefault("DATA_ROOT", str(_tmp / "data"))
os.environ.setdefault("BENCH_RESULTS", str(_tmp / "results"))
from app import jobs, nightly  # noqa: E402

RECEIVED = []


def child_env(tmp: str, **extra) -> dict:
    """Environment for a command run against its own empty data folder, results folder and index."""
    env = {k: v for k, v in os.environ.items() if k not in ("TF_HOME", "HF_HOME", "VENVS", "INPUTS", "BENCH_DB", "BENCH_ALERT_WEBHOOK")}
    env.update(DATA_ROOT=f"{tmp}/data", BENCH_RESULTS=f"{tmp}/results", BENCH_MACHINE="cdac", **extra)
    return env


def index_rows(tmp: str) -> list[dict]:
    """The runs in that folder's index, read straight from the SQLite file."""
    path = Path(tmp) / "results" / "bench.sqlite"
    if not path.exists():
        return []
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM runs ORDER BY created, id")]
    except sqlite3.OperationalError:        # the tables are not there yet
        return []
    finally:
        con.close()


class Channel(BaseHTTPRequestHandler):
    """Stands in for the alert channel's incoming webhook."""

    def do_POST(self):
        RECEIVED.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


class NightlyTests(unittest.TestCase):
    def setUp(self):
        RECEIVED.clear()

    def test_a_clean_run_raises_nothing(self):
        summary = {"total_usd_month_at_util": 1.05, "slo_missed": [], "below_floor": []}
        baseline = {"id": "cdac-base", "summary": {"total_usd_month_at_util": 1.0}}
        self.assertEqual(nightly.find_problems("done", summary, baseline, 0.10), [])
        self.assertIn("all checks passed", nightly.message("r1", "nightly", [], summary, baseline))
        self.assertIn("No baseline", nightly.message("r1", "nightly", [], summary, None))

    def test_each_check_is_reported(self):
        summary = {"total_usd_month_at_util": 1.30, "slo_missed": ["3. OCR (10 pages)"], "below_floor": ["ASR word error rate"]}
        baseline = {"id": "cdac-base", "summary": {"total_usd_month_at_util": 1.0}}
        problems = nightly.find_problems("partial", summary, baseline, 0.10)
        self.assertEqual(len(problems), 4, problems)
        text = nightly.message("r1", "nightly", problems, summary, baseline)
        for part in ("'partial'", "3. OCR", "ASR word error rate", "up 30%", "cdac-base", "4 thing(s)"):
            self.assertIn(part, text)
        self.assertEqual(nightly.find_problems("failed", None, None, 0.10), ["The run ended as 'failed', not 'done'.", "There is no cost report."])
        self.assertEqual(nightly.find_problems("done", {"total_usd_month_at_util": 1.30}, None, 0.10), [])   # no baseline: not compared

    def test_demo_run_posts_to_the_alert_channel(self):
        server = HTTPServer(("127.0.0.1", 0), Channel)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                plan = Path(tmp) / "plan.yaml"
                plan.write_text("name: nightly-test\nmode: quick\nengine: demo\ncells:\n  asr: [indic-transcribe]\n")
                env = child_env(tmp, BENCH_ALERT_WEBHOOK=f"http://127.0.0.1:{server.server_port}/hook")
                done = subprocess.run([sys.executable, "-m", "app.nightly", str(plan), "--always-notify"], cwd=ROOT, env=env,
                                      capture_output=True, text=True, timeout=300)
                self.assertIn(done.returncode, (0, 1), done.stdout + done.stderr)
                runs = [d for d in (Path(tmp) / "results").iterdir() if d.is_dir() and d.name.endswith("-nightly")]
                self.assertEqual(len(runs), 1)
                self.assertTrue((runs[0] / "report.json").exists(), done.stdout + done.stderr)
                self.assertEqual(len(RECEIVED), 1)
                self.assertIn(runs[0].name, RECEIVED[0]["text"])
                self.assertNotIn("/hook", done.stdout + done.stderr)            # the channel address is never printed
                # the finished run is in the web app's index, marked as the nightly schedule's
                rows = index_rows(tmp)
                self.assertEqual([(r["id"], r["source"], r["user"], r["pid"]) for r in rows], [(runs[0].name, "nightly", "nightly", None)])
                self.assertIn(rows[0]["status"], ("done", "partial"))
                self.assertTrue(rows[0]["summary"] and rows[0]["ended"])

                bad = subprocess.run([sys.executable, "-m", "app.nightly", str(Path(tmp) / "missing.yaml")], cwd=ROOT, env=env,
                                     capture_output=True, text=True, timeout=120)
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(len(RECEIVED), 2)
                self.assertIn("could not start", RECEIVED[1]["text"])
        finally:
            server.shutdown()
            server.server_close()

    def test_a_running_nightly_run_is_listed_and_can_be_cancelled_from_the_app(self):
        server = HTTPServer(("127.0.0.1", 0), Channel)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        first = None
        try:
            with tempfile.TemporaryDirectory() as tmp:
                plan = Path(tmp) / "plan.yaml"         # the tutor workload runs long enough to be caught in progress
                plan.write_text("name: nightly-test\nmode: quick\nengine: demo\ncells:\n  socratic: [gemma31b-w4]\n")
                env = child_env(tmp, BENCH_ALERT_WEBHOOK=f"http://127.0.0.1:{server.server_port}/hook")
                first = subprocess.Popen([sys.executable, "-m", "app.nightly", str(plan)], cwd=ROOT, env=env,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                deadline, rows = time.time() + 60, []
                while time.time() < deadline and first.poll() is None and not rows:
                    rows = [r for r in index_rows(tmp) if r["status"] == "running"]
                    time.sleep(0.2)
                self.assertEqual(len(rows), 1, "the nightly run never showed up as running in the index")
                run = rows[0]
                self.assertEqual((run["source"], run["user"], run["kind"]), ("nightly", "nightly", "benchmark"))
                self.assertTrue(run["id"].endswith("-nightly") and run["pid"] and run["started"])

                # a second nightly run does not start on top of it
                second = subprocess.run([sys.executable, "-m", "app.nightly", str(plan)], cwd=ROOT, env=env,
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(second.returncode, 2, second.stdout + second.stderr)
                self.assertIn(f"skipped: another run is in progress ({run['id']})", second.stdout)

                # Cancel, as the web app does it for any run in its index
                cancel = subprocess.run([sys.executable, "-c", "import sys; from app import jobs; print(jobs.runner.cancel(sys.argv[1])['cancelling'])", run["id"]],
                                        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(cancel.stdout.strip(), "True", cancel.stdout + cancel.stderr)
                out, _ = first.communicate(timeout=180)
                self.assertEqual(first.returncode, 1, out)                      # a cancelled nightly run raises an alert
                self.assertIn("'cancelled'", out)
                end = [r for r in index_rows(tmp) if r["id"] == run["id"]][0]
                self.assertEqual((end["status"], end["pid"]), ("cancelled", None))
                self.assertTrue(end["ended"])
                self.assertEqual(len(RECEIVED), 2)
                self.assertIn("skipped", RECEIVED[0]["text"])
                self.assertIn("'cancelled'", RECEIVED[1]["text"])
        finally:
            if first and first.poll() is None:
                first.kill()
            server.shutdown()
            server.server_close()

    def test_an_adopted_run_holds_its_gpus_until_it_is_closed(self):
        code = """
import json, os, subprocess, sys
from pathlib import Path
from app import db, jobs, nightly
plan = {"name": "n", "mode": "quick", "engine": "vllm", "machine": "cdac", "cells": {}}
run = jobs.runner.adopt("cdac-x-nightly", plan, Path(os.environ["BENCH_RESULTS"]), [0, 1], os.getpid(), "nightly", "nightly")
out = {"status": run["status"], "source": run["source"], "busy": jobs.runner.busy(), "active": nightly.active_runs()}
dead = subprocess.Popen([sys.executable, "-c", "pass"])
dead.wait()
db.execute("INSERT INTO runs (id, status, dir, created, pid) VALUES ('stale', 'running', '.', '2026-01-01 00:00:00', ?)", (dead.pid,))
db.execute("INSERT INTO runs (id, status, dir, created) VALUES ('waiting', 'queued', '.', '2026-01-01 00:00:01')")
out["active_with_stale"] = sorted(nightly.active_runs())
jobs.runner.close("cdac-x-nightly", 0, wait_s=0)
out["closed"] = jobs.runner.get("cdac-x-nightly")["status"]
out["busy_after"] = jobs.runner.busy()
print(json.dumps(out))
"""
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=child_env(tmp), capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual((out["status"], out["source"]), ("running", "nightly"))
        self.assertEqual(out["busy"], {"0": "cdac-x-nightly", "1": "cdac-x-nightly"})     # a run from the app waits for these
        self.assertEqual(out["active"], ["cdac-x-nightly"])
        self.assertEqual(out["active_with_stale"], ["cdac-x-nightly", "waiting"])          # the entry with no process is not counted
        self.assertEqual(out["closed"], "failed")                                          # it ended without writing a result
        self.assertEqual(out["busy_after"], {})

    def test_process_gone_is_true_only_when_the_process_does_not_exist(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        self.assertTrue(jobs.process_gone(child.pid))
        self.assertTrue(jobs.process_gone(None))
        self.assertFalse(jobs.process_gone(os.getpid()))


if __name__ == "__main__":
    unittest.main()
