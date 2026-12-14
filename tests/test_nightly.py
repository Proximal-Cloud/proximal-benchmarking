"""Nightly run: the checks that raise an alert, and one demo-engine run that posts to a stand-in alert channel."""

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
_tmp = Path(tempfile.mkdtemp(prefix="nightly-unit-"))
os.environ.setdefault("DATA_ROOT", str(_tmp / "data"))
os.environ.setdefault("BENCH_RESULTS", str(_tmp / "results"))
from app import nightly  # noqa: E402

RECEIVED = []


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
                env = {k: v for k, v in os.environ.items() if k not in ("TF_HOME", "HF_HOME", "VENVS", "INPUTS", "BENCH_DB")}
                env.update(DATA_ROOT=f"{tmp}/data", BENCH_RESULTS=f"{tmp}/results", BENCH_MACHINE="cdac",
                           BENCH_ALERT_WEBHOOK=f"http://127.0.0.1:{server.server_port}/hook")
                done = subprocess.run([sys.executable, "-m", "app.nightly", str(plan), "--always-notify"], cwd=ROOT, env=env,
                                      capture_output=True, text=True, timeout=300)
                self.assertIn(done.returncode, (0, 1), done.stdout + done.stderr)
                runs = [d for d in (Path(tmp) / "results").iterdir() if d.is_dir() and d.name.endswith("-nightly")]
                self.assertEqual(len(runs), 1)
                self.assertTrue((runs[0] / "report.json").exists(), done.stdout + done.stderr)
                self.assertEqual(len(RECEIVED), 1)
                self.assertIn(runs[0].name, RECEIVED[0]["text"])
                self.assertNotIn("/hook", done.stdout + done.stderr)            # the channel address is never printed

                bad = subprocess.run([sys.executable, "-m", "app.nightly", str(Path(tmp) / "missing.yaml")], cwd=ROOT, env=env,
                                     capture_output=True, text=True, timeout=120)
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(len(RECEIVED), 2)
                self.assertIn("could not start", RECEIVED[1]["text"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
