import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from tts_compare import compare
from tts_workload import playback, workload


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

        from tts_waveform import measure_level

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
            patch("tts_waveform.request", respond),
        ):
            args = SimpleNamespace(
                out=Path(tmp),
                repeats=1,
                arrival_rate=1000,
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
