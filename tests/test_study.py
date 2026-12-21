import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_evidence import POLICY, fixture

from bench.reporting.decision import selections
from bench.reporting.media import media_rows
from bench.reporting.protocol import protocol
from bench.reporting.study import collect, ledger_faults, publish


class StudyTests(unittest.TestCase):
    def test_repeatability(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"result.json"
            out = Path(tmp)/"study"
            data = dict(bench="llm_sessions", run={"id":"sample", "criteria":POLICY},
                        target={"gpus":2}, levels=[fixture()], samples=[{"output":"PRIVATE"}])
            source.write_text(json.dumps(data))
            saved = source.read_bytes()
            initial = collect([source], .2)
            self.assertEqual(collect([source], .2), initial)
            self.assertEqual(initial["rows"][0]["on_time"], 19)
            new = collect([source], .2, 80)
            self.assertEqual(new["rows"][0]["on_time"], 20)
            self.assertEqual(new["sources"], collect([source], .4, 80)["sources"])
            self.assertAlmostEqual(new["rows"][0]["usd_per_1000_on_time"], 1/3)
            self.assertNotEqual(new["study_id"], initial["study_id"])
            publish(new, out)
            with self.assertRaises(FileExistsError):
                publish(new, out)
            self.assertEqual(source.read_bytes(), saved)
            self.assertEqual(json.loads((out/"manifest.json").read_text()), new)
            with (out/"loads.csv").open() as f:
                self.assertEqual(next(csv.DictReader(f))["on_time"], "20")
            for file in out.iterdir():
                text = file.read_text()
                self.assertIn("sample/0", text)
                self.assertNotIn("PRIVATE", text)

    def test_ledger_faults(self):
        ledger = Path(__file__).resolve().parents[1] / "docs/benchmark-reports/intel-serving.csv"
        self.assertEqual(ledger_faults(ledger, {"llm"}), ["llm trial 2", "llm trial 8"])

    def test_judge_identity(self):
        grade = dict(bench="tutor_judge", conversations_sha256="input", score=.9,
                     rubric={"sha256": "one"}, grades=[dict(id="a", score=.9)])
        self.assertNotEqual(protocol(grade), protocol(dict(grade, rubric={"sha256": "two"})))
        self.assertNotEqual(protocol(grade), protocol(dict(grade, grades=[dict(id="b", score=.9)])))
        self.assertEqual(protocol(grade), protocol(dict(grade, score=.8)))
        self.assertIsNone(protocol(dict(grade, score=None)))

    def test_web_timing_summary(self):
        from app.results import benchmarks

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"socratic_example.json"
            path.write_text(json.dumps(dict(bench="llm_sessions", target={"gpus": 2}, levels=[fixture()])))
            timing = benchmarks(Path(tmp), 100)[0]["levels"][0]["timing"]
            self.assertEqual((timing["issued"], timing["passed"], timing["worst_pass"]), (20, 19, 0))
            self.assertEqual(timing["gpu_seconds"], 120)

    def test_choices_are_distinct(self):
        rows = [dict(clients=i, load_id=i, status="qualified" if i < 4 else "failed",
                     output_tok_s=rate, on_time_per_min=on_time)
                for i, rate, on_time in [(1, 10, 3), (2, 20, 2), (3, 15, 1), (4, 25, 0)]]
        self.assertEqual(selections(rows), dict(highest_passing_load=3, peak_output=4,
                                                best_on_time_rate=1, cost_basis=2))

    def test_live_checks(self):
        level = dict(users=2, planned=10, issued=9, ok=9, live_passed=9)
        row, = media_rows(dict(bench="tts_waveform", levels=[level], input_origin="text"))
        self.assertEqual(row["status"], "failed")
        ocr = dict(bench="ocr", run={"criteria":{"latency_p95_s_max":15}},
                   input_origin="placeholder", levels=[dict(workers=1, planned=1, pages=1,
                   pages_per_s=1, latency_s={"p95":1}, errors=0, stop_reason="page_limit")])
        self.assertEqual(next(media_rows(ocr))["status"], "smoke only")
        asr = dict(bench="served_asr", input_origin="manifest", limit_s=2, levels=[
            dict(users=2, sent=4, completed=4, e2e_s={"p95":1}, quality={"hi":dict(words=20, word_errors=4)})])
        row, = media_rows(asr)
        self.assertEqual((row["status"], row["wer"]), ("qualified", .2))
