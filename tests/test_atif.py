import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("atif"), "Install requirements-atif.txt for the optional adapter")
class AtifTests(unittest.TestCase):
    def setUp(self):
        self.session = json.loads(Path(__file__).with_name("fixtures").joinpath("agent/session.json").read_text())

    def test_retry_and_helper(self):
        from bench.evidence.atif import export

        with tempfile.TemporaryDirectory() as tmp:
            output = export(self.session, Path(tmp) / "trace")
            records = [json.loads(line) for line in output.read_text().splitlines()]
            totals = next(r["trajectory"]["final_metrics"] for r in records if r["type"] == "trajectory")
            self.assertEqual(totals["total_llm_calls"], 3)
            for key in ("input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens", "cost_usd"):
                self.assertAlmostEqual(totals["total_"+key], sum(c[key] for c in self.session["calls"]))
            steps = [r["step"] for r in records if r["type"] == "step"]
            self.assertEqual(steps[1]["extensions"]["com.proximal.benchmark"]["retry_of"], "a")
            self.assertEqual(steps[2]["extensions"]["com.proximal.benchmark"]["role"], "helper")
            self.assertEqual(steps[0]["stop_reason"], "timed_out")

    def test_reject_untrusted_fields(self):
        from bench.evidence.atif import events

        for invalid in (dict(prompt="private"), dict(cache_read_tokens=101), dict(id="a"), dict(retry_of="missing")):
            call = dict(self.session["calls"][1], **invalid)
            with self.assertRaises(ValueError):
                list(events(dict(self.session, calls=[self.session["calls"][0], call])))
