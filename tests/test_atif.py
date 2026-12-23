import json
import tempfile
import unittest
from pathlib import Path


class AtifTests(unittest.TestCase):
    def setUp(self):
        self.session = json.loads(
            Path(__file__).with_name("fixtures").joinpath("agent/session.json").read_text()
        )

    def test_retry_and_helper(self):
        from bench.evidence.atif import export

        with tempfile.TemporaryDirectory() as tmp:
            output = export(self.session, Path(tmp) / "trace")
            records = [json.loads(line) for line in output.read_text().splitlines()]
            totals = next(r["trajectory"]["final_metrics"] for r in records if r["type"] == "trajectory")
            self.assertEqual(totals["total_llm_calls"], 3)
            for key in ("input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens", "cost_usd"):
                self.assertAlmostEqual(totals["total_" + key], sum(c[key] for c in self.session["calls"]))
            steps = [r["step"] for r in records if r["type"] == "step"]
            self.assertEqual(steps[1]["extensions"]["com.proximal.benchmark"]["retry_of"], "a")
            self.assertEqual(steps[2]["extensions"]["com.proximal.benchmark"]["role"], "helper")
            self.assertEqual(steps[0]["stop_reason"], "timed_out")

    def test_reject_untrusted_fields(self):
        from bench.evidence.atif import events

        for invalid in (
            dict(prompt="private"),
            dict(cache_read_tokens=101),
            dict(id="a"),
            dict(retry_of="missing"),
        ):
            call = dict(self.session["calls"][1], **invalid)
            with self.assertRaises(ValueError):
                list(events(dict(self.session, calls=[self.session["calls"][0], call])))


class BenchmarkTraceTests(unittest.TestCase):
    def setUp(self):
        from bench.evidence.records import run_record

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.run = run_record("trial", {}, {})
        self.output = self.root / "traces" / self.run["id"]

    def publish(self, workload, **data):
        import atif

        from bench.evidence.records import publish_traces

        publish_traces(self.root / "summary.json", dict(bench=workload, run=self.run, **data))
        for name in ("events.atif-e.jsonl", "trajectories.atif.jsonl"):
            path = self.output / name
            self.assertEqual(atif.validate(path), [])
            self.assertNotIn("PRIVATE", path.read_text())
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_interleaved_sessions_and_redaction(self):
        from bench.evidence.atif.mapping import NS

        records = self.publish(
            "llm_sessions",
            target_name="https://PRIVATE.example/model",
            levels=[
                dict(
                    concurrency=2,
                    requests=[
                        dict(
                            session="PRIVATE",
                            request_id="PRIVATE-a",
                            t_start=100,
                            t_end=101,
                            outcome="timeout",
                        ),
                        dict(session="b", t_start=100, t_end=102, outcome="completed", text="PRIVATE"),
                        dict(
                            session="PRIVATE",
                            request_id="b",
                            retry_of="PRIVATE-a",
                            outcome="completed",
                            t_start=102,
                            t_end=104,
                            prompt_tokens=8,
                            completion_tokens=3,
                            ttft_s=0.25,
                            tpot_ms=55,
                            cached_tokens=2,
                            compacted=True,
                        ),
                    ],
                )
            ],
        )
        steps = [r["step"] for r in records if r["type"] == "step"]
        self.assertEqual(len(steps), 3)
        self.assertEqual(len({r["trajectory_id"] for r in records if r["type"] == "step"}), 2)
        retry = next(s for s in steps if s["extensions"][NS].get("retry_of"))
        failed = next(s for s in steps if s["stop_reason"] == "timed_out")
        self.assertEqual(retry["extensions"][NS]["retry_of"], failed["extensions"][NS]["request_id"])
        self.assertEqual(retry["metrics"]["duration_ms"], 2000)
        self.assertEqual(retry["metrics"]["time_to_first_token_ms"], 250)
        self.assertNotIn("cost_usd", retry["metrics"])
        self.assertNotIn("input_tokens", failed.get("metrics", {}))

    def test_live_media_has_no_llm_calls(self):
        from bench.evidence.atif.mapping import NS

        (self.root / "requests.jsonl").write_text(
            '{"text":"PRIVATE","audio_s":5,"e2e_s":1,"usable":true,"stall_s":0}\n'
            '{"error":"PRIVATE","e2e_s":3}\n'
        )
        records = self.publish("tts_waveform", levels=[dict(users=2, issued=2, planned=6)])
        steps = [r["step"] for r in records if r["type"] == "step"]
        self.assertEqual(len(steps), 2)
        self.assertEqual(steps[0]["extensions"][NS]["duration_ms"], 1000)
        self.assertEqual(steps[1]["extensions"][NS]["outcome"], "errored")
        for row in records:
            if row["type"] == "trajectory":
                self.assertEqual(row["trajectory"].get("final_metrics", {}).get("total_llm_calls", 0), 0)

    def test_served_asr_keeps_only_numeric_evidence(self):
        from bench.evidence.atif.mapping import NS

        rows = [
            dict(text="PRIVATE", clip="PRIVATE", e2e_s=0.5, queue_s=0.1, service_s=0.3),
            dict(error="PRIVATE", e2e_s=1),
        ]
        (self.root / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        quality = {"en": dict(words=5, word_errors=1)}
        output = self.publish("served_asr", levels=[dict(users=1, sent=2, quality=quality)])
        calls = [record["step"]["extensions"][NS] for record in output if record["type"] == "step"]
        self.assertEqual(calls[0]["load_wer"], 0.2)
        self.assertEqual(calls[0]["service_s"], 0.3)
        self.assertEqual(calls[1]["outcome"], "errored")

    def test_ocr_without_page_or_source(self):
        from bench.evidence.atif.mapping import NS

        folder = self.root / "ocr" / "workers-1"
        folder.mkdir(parents=True)
        (folder / "requests.jsonl").write_text(
            json.dumps(
                dict(
                    ok=True,
                    page_id="PRIVATE",
                    source="PRIVATE",
                    latency_s=0.25,
                    quality=dict(reference_chars=50, character_edits=5),
                )
            )
        )
        rows = self.publish("ocr", artifacts="ocr", levels=[dict(workers=1)])
        self.assertAlmostEqual(rows[-1]["step"]["extensions"][NS]["region_cer"], 0.1)

    def test_stopped_loads_are_visible_without_fabricating_steps(self):
        from bench.evidence.atif.mapping import export_result

        for workload in ("standard", "full-context"):
            data = dict(bench=workload, run=self.run, levels=[],
                        measurements=[dict(load_id="a", stop_reason="wall_budget")])
            manifest = export_result(self.root / "result.json", data, self.root / workload)
            self.assertEqual(manifest["unavailable"], [0])
            self.assertEqual(manifest["steps"], 0)

    def test_stopped_loads_before_and_after_a_public_result(self):
        from bench.evidence.atif.mapping import NS

        folder = self.root / "raw" / "c2"
        folder.mkdir(parents=True)
        raw = dict(completed=1, ttfts=[.2], latencies=[.3], output_lens=[11])
        (folder / "raw.json").write_text(json.dumps(raw))
        rows = self.publish("standard", artifacts="raw", levels=[dict(load_id="b", concurrency=2)],
                            measurements=[dict(load_id=key) for key in "abc"])
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["unavailable"], [0, 2])
        step, = [r["step"] for r in rows if r["type"] == "step"]
        self.assertEqual(step["extensions"][NS]["load_index"], 1)

    def test_invalid_trace_is_never_published(self):
        from unittest.mock import patch

        with patch("atif.validate", return_value=["bad data"]):
            with self.assertRaisesRegex(ValueError, "Invalid"):
                self.publish("asr", requests=[dict(latency_s=1)])
        self.assertFalse(self.output.exists())

    def test_failed_validation_preserves_native_asr(self):
        from unittest.mock import patch

        from bench.evidence.records import write_result

        path = self.root / "asr.json"
        with patch("atif.validate", return_value=["bad data"]), self.assertRaisesRegex(ValueError, "Invalid"):
            write_result(path, dict(bench="asr", backend="nemo", run=self.run, requests=[dict(latency_s=1)]))
        self.assertEqual(json.loads(path.read_text())["backend"], "nemo")
        self.assertFalse(self.output.exists())

    def test_model_worker_uses_benchmark_interpreter(self):
        import os
        import sys
        from unittest.mock import patch

        from bench.evidence.records import write_result

        (self.root / "bench").symlink_to(sys.prefix, target_is_directory=True)
        with patch.dict(os.environ, VENVS=str(self.root)), patch.object(sys, "version_info", (3, 11)):
            write_result(
                self.root / "summary.json",
                dict(bench="asr", run=self.run, requests=[dict(latency_s=1, wer=0.02)]),
            )
        self.assertTrue((self.output / "trajectories.atif.jsonl").exists())

    def test_no_export_during_checkpoints(self):
        from unittest.mock import patch

        from bench.evidence.records import write_result

        with patch("bench.evidence.records.publish_traces") as publish:
            write_result(self.root / "summary.json", dict(run=self.run), checkpoint=True)
            publish.assert_not_called()

    def test_export_budget(self):
        requests = [dict(session=i % 8, t_start=i, t_end=i + 0.25, outcome="completed") for i in range(256)]
        self.publish("llm_sessions", levels=[dict(requests=requests)])
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["steps"], len(requests))
        self.assertLess(manifest["export_s"], 5, "ATIF post-processing exceeded the CPU smoke budget")
