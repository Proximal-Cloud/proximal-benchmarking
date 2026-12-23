import asyncio
import io
import json
import sys
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.workloads.asr.batch import SpeechBatcher
from bench.workloads.asr.inputs import load_clips
from bench.workloads.asr.served import SpeechService, measure, parse_args


class FakeBackend:
    model = object()

    def transcribe(self, paths, lang, batch_size):
        with wave.open(paths[0]) as audio:
            return [f"{lang} {audio.getnframes()}"]


class ServedASRTest(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_uploads_and_quality(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as worker:
            root = Path(tmp)
            manifest = root / "audio.tsv"
            entries = []
            for lang, frames in (("en", 1600), ("hi", 3200)):
                path = root / f"{lang}.wav"
                with wave.open(str(path), "wb") as audio:
                    audio.setparams((1, 2, 16000, frames, "NONE", "PCM"))
                    audio.writeframes(bytes(frames * 2))
                entries.append(f"{path.name}\t{lang}\t{lang} {frames}")
            manifest.write_text("\n".join(entries))
            clips, skipped = load_clips(manifest)
            self.assertEqual(skipped, 0)
            app = web.Application()
            app.router.add_post(
                "/asr", SpeechService(FakeBackend(), worker, 2).transcribe
            )
            async with TestClient(TestServer(app)) as client:
                out = io.StringIO()
                result = await measure(client, "/asr", clips * 2, 2, 2, out)
                self.assertTrue(result["latency_pass"])
                self.assertEqual(result["completed"], 4)
                self.assertEqual(result["quality"]["en"]["wer"], 0)
                self.assertEqual(result["quality"]["hi"]["cer"], 0)
                self.assertEqual(
                    len(
                        {json.loads(line)["id"] for line in out.getvalue().splitlines()}
                    ),
                    4,
                )
                failure = await measure(client, "/missing", clips, 1, 2, io.StringIO())
                self.assertFalse(failure["latency_pass"])
                self.assertEqual(failure["completed"], 0)

    def test_batch_options(self):
        required = ["--manifest", "audio.tsv", "--out", "out", "--device", "xpu"]
        defaults = parse_args(required)
        self.assertEqual((defaults.batch_size, defaults.batch_wait_ms), (1, 5))
        for size in (10, 12, 14, 16, 20, 24, 32):
            options = parse_args(required + ["--batch-size", str(size)])
            self.assertEqual(options.batch_size, size)
        for flags in (
            ["--batch-size", "0"],
            ["--backend", "nemo", "--batch-size", "20"],
        ):
            with (
                self.subTest(flags=flags),
                patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(required + flags)

    async def test_full_batch_and_partial_tail_keep_upload_order(self):
        def echo(model, paths, languages):
            return [
                Path(path).read_text() + lang
                for path, lang in zip(paths, languages, strict=True)
            ]

        with ThreadPoolExecutor(1) as worker, patch("bench.workloads.asr.batch.decode_batch", echo):
            batcher = SpeechBatcher(FakeBackend(), worker, 40, max_batch=20)
            languages = ["hi", "mr", "kn"] * 8
            results = await asyncio.gather(
                *(
                    batcher.transcribe(str(i).encode(), lang, 0)
                    for i, lang in enumerate(languages)
                )
            )
        self.assertEqual([r["batch_size"] for r in results], [20] * 20 + [4] * 4)
        self.assertEqual(
            [r["text"] for r in results],
            [str(i) + lang for i, lang in enumerate(languages)],
        )

    async def test_pairing_flush_and_failure(self):
        class Backend:
            model = object()

            def transcribe(self, paths, language, batch_size):
                return [language]

        with ThreadPoolExecutor(1) as worker:
            batcher = SpeechBatcher(Backend(), worker, 5)
            single = await batcher.transcribe(b"single", "hi", 0)
            self.assertEqual((single["text"], single["batch_size"]), ("hi", 1))

            def echo(model, paths, languages):
                return [
                    Path(path).read_text() + lang
                    for path, lang in zip(paths, languages, strict=True)
                ]

            async def pair():
                return await asyncio.gather(
                    batcher.transcribe(b"a", "hi", 0),
                    batcher.transcribe(b"b", "mr", 0),
                    return_exceptions=True,
                )

            with patch("bench.workloads.asr.batch.decode_batch", side_effect=echo) as decode:
                responses = await pair()
                decode.assert_called_once()
                self.assertEqual(
                    [(r["text"], r["batch_size"]) for r in responses],
                    [("ahi", 2), ("bmr", 2)],
                )
            with patch("bench.workloads.asr.batch.decode_batch", side_effect=echo):
                batcher = SpeechBatcher(Backend(), worker, 5, max_batch=4)
                responses = await asyncio.gather(
                    *(batcher.transcribe(b"x", "hi", 0) for _ in range(4))
                )
                self.assertEqual([r["batch_size"] for r in responses], [4] * 4)
            with patch(
                "bench.workloads.asr.batch.decode_batch", side_effect=ValueError("decode failed")
            ):
                self.assertTrue(all(isinstance(r, ValueError) for r in await pair()))
