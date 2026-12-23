import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.workloads.tts.compare import compare
from bench.workloads.tts.inputs import playback, workload


class WorkloadTest(unittest.TestCase):
    def test_stalls_before_and_after_onset(self):
        row = playback([(0, 100), (0.3, 100), (0.7, 100)], 0.1, 150, 1000)
        self.assertEqual(row["stall_count"], 2)
        self.assertAlmostEqual(row["stall_s"], 0.5)
        self.assertAlmostEqual(row["longest_stall_s"], 0.3)
        self.assertAlmostEqual(row["audible_start_s"], 0.35)

    def test_short_clip_plays_at_final_chunk(self):
        row = playback([(0.1, 50), (0.2, 50)], 0.25, 10, 1000)
        self.assertAlmostEqual(row["audible_start_s"], 0.21)
        self.assertEqual(row["stall_count"], 0)

    def test_regression_order_and_seeds_match(self):
        path = (
            Path(__file__).resolve().parents[1] / "config/tts/seed1004-regression.jsonl"
        )
        self.assertEqual(workload(manifest=path), workload()[:5])

    def test_comparison_matches_reordered_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legs = [root / "ref", root / "cand"]
            for folder, order in zip(legs, ["xy", "yx"]):
                folder.mkdir()
                rows = []
                for i, key in enumerate(order):
                    rows.append(
                        {
                            "prompt_id": key,
                            "seed": 100,
                            "users": 1,
                            "index": i,
                            "language": "hi",
                            "text": key,
                            "speaker": "Amit",
                            "audio_s": 1,
                            "e2e_s": 2,
                            "wav": f"{key}.wav",
                        }
                    )
                    (folder / f"{key}.wav").write_bytes(b"placeholder")
                (folder / "requests.jsonl").write_text("\n".join(map(json.dumps, rows)))
            out = root / "report"
            compare([legs], out, 1, 1)
            report = json.loads((out / "comparison.json").read_text())
            self.assertEqual(report["restarts"][0]["paired_valid"], 2)
            self.assertIsNone(report["by_language"][0]["e2e_delta_s"]["ci95"])
            self.assertEqual(len(list((out / "listeners").glob("*.wav"))), 4)


class ArrivalTest(unittest.IsolatedAsyncioTestCase):
    async def test_missed_arrivals_count_queue_delay_and_failed_jobs(self):
        import asyncio
        from types import SimpleNamespace
        from unittest.mock import patch

        from bench.workloads.tts.waveform import measure_level

        calls = 0

        async def respond(*args):
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(0.02)
                return {"error": "incomplete", "finish_reason": "length", "e2e_s": 0.02}
            return {
                "audible_start_s": 0.001,
                "e2e_s": 0.01,
                "audio_s": 0.1,
                "stall_s": 0,
                "speed": 10,
                "chunks": 1,
                "first_audio_s": 0.001,
                "after_start_speed": None,
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("bench.workloads.tts.waveform.request", respond),
        ):
            args = SimpleNamespace(
                out=Path(tmp),
                repeats=1,
                arrival_rate=1000,
                arrival_pattern="fixed",
                arrival_seed=1004,
                buffer_s=0.25,
                audible_budget_s=0.005,
                stall_budget_s=0,
            )
            level = await measure_level(args, None, workload()[:2], 1, None, 1.2)
            self.assertEqual(
                (level["planned"], level["issued"], level["ok"], level["usable"]),
                (2, 2, 1, 0),
            )
            rows = list(
                map(json.loads, (args.out / "requests.jsonl").read_text().splitlines())
            )
            self.assertGreater(rows[1]["scheduled_audible_start_s"], 0.005)
            self.assertEqual(level["service_target_met"], 1)
            self.assertEqual(level["live_passed"], 0)
            self.assertAlmostEqual(
                level["timed_end_unix"] - level["timed_start_unix"],
                level["wall_s"],
                places=5,
            )

    async def test_live_pass_requires_onset_playback_and_speed(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from bench.workloads.tts.waveform import measure_level

        valid = {
            "audible_start_s": 0.5,
            "first_audio_s": 0.4,
            "e2e_s": 2,
            "audio_s": 2,
            "stall_s": 0,
            "speed": 1,
            "chunks": 3,
            "after_start_speed": 1.2,
        }
        responses = [
            valid,
            {**valid, "after_start_speed": 1.1},
            {**valid, "stall_s": 0.1},
            {**valid, "audible_start_s": 1.6},
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("bench.workloads.tts.waveform.request", side_effect=responses),
        ):
            args = SimpleNamespace(
                out=Path(tmp),
                repeats=1,
                arrival_rate=None,
                arrival_pattern="fixed",
                arrival_seed=1004,
                buffer_s=0.25,
                audible_budget_s=1.5,
                stall_budget_s=0,
            )
            level = await measure_level(args, None, workload()[:4], 1, None, 1.2)
        self.assertEqual(level["usable"], 2)
        self.assertEqual(level["service_target_met"], 2)
        self.assertEqual(level["live_passed"], 1)


class ScheduleTest(unittest.TestCase):
    def test_poisson_schedule_is_repeatable_and_nonuniform(self):
        from itertools import pairwise

        from bench.workloads.tts.waveform import arrival_offsets

        offsets = arrival_offsets(10, 2, "poisson", 42)
        self.assertEqual(offsets, arrival_offsets(10, 2, "poisson", 42))
        self.assertGreater(offsets[0], 0)
        self.assertTrue(all(b > a for a, b in pairwise(offsets)))
        self.assertNotEqual(offsets, arrival_offsets(10, 2, "fixed", 42))


class CoverageTest(unittest.TestCase):
    def test_restarts_count_one_prompt_and_preserve_unissued_rows(self):
        from bench.workloads.tts.coverage import audit

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.jsonl"
            prompts = [vars(p) for p in workload()[:2]]
            manifest.write_text("\n".join(map(json.dumps, prompts)))
            runs = [root / "a", root / "b"]
            for run in runs:
                run.mkdir()
                info = {
                    "repeats": 1,
                    "levels": [{"users": 1, "issued": 1, "ok": 0, "planned": 2}],
                }
                (run / "summary.json").write_text(json.dumps(info))
                row = {
                    **prompts[0],
                    "users": 1,
                    "index": 0,
                    "usable": False,
                    "error": "truncated",
                    "finish_reason": "length",
                }
                (run / "requests.jsonl").write_text(json.dumps(row))
            report = audit(manifest, runs)
            self.assertEqual(report["selected_distinct"], 2)
            self.assertEqual(report["issued_distinct"], 1)
            self.assertEqual(report["completed_distinct"], 0)
            self.assertEqual(
                sum(level["length_failures"] for level in report["levels"]), 2
            )
            (runs[0] / "summary.json").write_text(
                json.dumps({**info, "workload_sha256": "different"})
            )
            with self.assertRaisesRegex(ValueError, "workload hash mismatch"):
                audit(manifest, runs)
