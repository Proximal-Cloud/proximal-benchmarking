import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.comparison import cost_change
from app.results import summary
from bench.reporting import paired
from bench.reporting.protocol import protocol


def public(count):
    return dict(bench="standard", dataset="sharegpt", dataset_sha256="dataset", request_rate="inf",
                seed=0, measurements=[dict(planned=count)],
                run=dict(workload="sharegpt", criteria=dict(all_planned_requests_complete=True),
                         stop_condition=dict(concurrency=[4], planned_prompts=[count], max_warmups=16)))


def tutor(name, seed, **changes):
    result = dict(bench="llm_sessions", profile_name="socratic", profile={"turn_output_tokens": 128},
                  force_output_length=True, think_time_s=0, seed=seed, workload_sha256="inputs",
                  run=dict(id=name, workload="socratic", criteria={"llm_ttft_p95_s": 3},
                           stop_condition=dict(concurrency="4", duration_s=30, warmup_turns=2,
                                               request_timeout_s=15, max_retries_per_turn=1)),
                  measurements=[dict(name="c4", unit="turns", planned=None, duration_s=30,
                                     completed=12, status="passed")])
    return {**result, **changes}


class ProtocolTests(unittest.TestCase):
    def test_mode_alone_or_missing_inputs_cannot_establish_identity(self):
        tts = dict(bench="tts", mode="hf")
        self.assertIsNone(protocol(tts))
        tts["run"] = dict(workload="TTS hf", criteria={"margin": 1}, stop_condition=dict(repeats=2))
        self.assertIsNone(protocol(tts))
        self.assertIsNotNone(protocol(dict(tts, workload_sha256="text")))
        self.assertIsNone(protocol(dict(public(40), dataset_sha256=None)))

    def test_public_exposure(self):
        short = public(40)
        self.assertIsNotNone(protocol(short))
        self.assertNotEqual(protocol(short), protocol(public(4000)))
        short["measurements"][0]["planned"] = 4000
        self.assertIsNone(protocol(short))
        del short["run"]["stop_condition"]["planned_prompts"]
        self.assertIsNone(protocol(short))

    def test_unversioned_protocol_cannot_select_cost_winner(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report = dict(protocols={"tts": "old"}, gpu_seconds_per_day=360, pricing={"usd_per_gpu_hour": .2},
                          spec={"billing": {"days_per_month": 30}, "gpu": {"utilization": .3}})
            (root / "report.json").write_text(json.dumps(report))
            base = summary(root)
            self.assertIsNone(cost_change(dict(base, gpu_seconds_per_day=180), base)["delta"])

    def compare(self, *runs):
        with tempfile.TemporaryDirectory() as folder:
            argv = ["paired", "--level", "c4"]
            for i, run in enumerate(runs):
                path = Path(folder) / f"{i}.json"
                path.write_text(json.dumps(run))
                if i % 2 == 0:
                    argv.append("--pair")
                argv.append(str(path))
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                paired.main()

    def test_pairs_match_inputs_lengths_and_seed(self):
        first = tutor("a", 10)
        self.compare(first, tutor("b", 10), tutor("c", 11), tutor("d", 11))
        self.assertNotEqual(protocol(first), protocol(tutor("b", 11)))
        for change in (dict(workload_sha256="other"), dict(workload_sha256=None),
                       dict(force_output_length=False), dict(seed=11)):
            with self.subTest(change=change), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.compare(first, {**tutor("b", 10), **change})
