import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.workloads.tts.waveform import SAMPLES_PER_FRAME, TOKENS_PER_FRAME, VLLM, Prompt, request


class AudioChunks:
    def __init__(self, chunks):
        self.samples = chunks

    async def chunks(self, prompt):
        for chunk in self.samples:
            yield chunk


class AudioTest(unittest.TestCase):
    def measure(self, chunks, times):
        prompt = Prompt("en", "Amit", "Hello.", 1)
        with (
            patch.dict(sys.modules, soundfile=MagicMock()),
            patch("bench.workloads.tts.waveform.time.perf_counter", side_effect=times),
        ):
            return asyncio.run(
                request(AudioChunks(chunks), prompt, Path("example.wav"), 0.25)
            )

    def test_measures_playable_samples_and_stalls(self):
        chunk = np.full(12000, 0.1)
        row = self.measure([chunk, chunk], [0, 0.2, 1.0, 1.01])
        self.assertEqual(row["audio_s"], 1)
        self.assertEqual(row["first_audio_s"], 0.2)
        self.assertAlmostEqual(row["e2e_rtf"], 1.01)
        self.assertAlmostEqual(row["input_chars_per_s"], len("Hello.") / 1.01)
        self.assertAlmostEqual(row["stall_s"], 0.3)

    def test_silent_or_nonfinite_audio_fails(self):
        for sample in (0, float("nan")):
            with self.subTest(sample=sample):
                row = self.measure([np.full(100, sample)], [0, 0.1, 0.2, 0.3])
                self.assertIn("error", row)


class CodecStreamTest(unittest.IsolatedAsyncioTestCase):
    async def decode_events(self, ids, finish="stop", corrupt=False):
        async def events():
            for i in range(0, len(ids), TOKENS_PER_FRAME):
                choice = {
                    "token_ids": ids[i : i + TOKENS_PER_FRAME],
                    "finish_reason": None,
                }
                yield b"data: " + json.dumps({"choices": [choice]}).encode()
            yield (
                b"data: "
                + json.dumps({"choices": [{"finish_reason": finish}]}).encode()
            )
            yield b"data: [DONE]"

        engine = VLLM.__new__(VLLM)
        engine.args = SimpleNamespace(
            base_url="http://localhost",
            served_model="test",
            flush_frames=1,
            lookahead_frames=1,
        )
        engine.stops = [-1]
        engine.tok = object()
        engine.executor = None
        engine.session = MagicMock()
        engine.session.post.return_value.__aenter__.return_value = SimpleNamespace(
            status=200, content=events()
        )

        def decode(tokens):
            n = len(tokens) // TOKENS_PER_FRAME
            samples = np.arange(n * SAMPLES_PER_FRAME, dtype=np.float32)
            if corrupt and n == 2:
                samples[0] = -1
            return samples

        engine.decode = decode
        with patch.dict(
            sys.modules, inference=SimpleNamespace(build_prompt=lambda *_: [1])
        ):
            return [
                chunk async for chunk in engine.chunks(Prompt("hi", "Amit", "test", 1))
            ]

    async def test_stream_matches_full_decode(self):
        chunks = await self.decode_events([1] * 3 * TOKENS_PER_FRAME)
        self.assertEqual(len(chunks), 3)
        np.testing.assert_array_equal(
            np.concatenate(chunks), np.arange(3 * SAMPLES_PER_FRAME)
        )

    async def test_incomplete_or_changed_audio_fails(self):
        for ids, finish, corrupt in [
            ([1] * 8, "stop", False),
            ([1] * 21, "length", False),
            ([1] * 21, "stop", True),
        ]:
            with (
                self.subTest(finish=finish, corrupt=corrupt),
                self.assertRaises(ValueError),
            ):
                await self.decode_events(ids, finish, corrupt)
