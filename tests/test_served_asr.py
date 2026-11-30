import io
import json
import sys
import tempfile
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from served_asr import SpeechService, load_clips, measure


class FakeBackend:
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
