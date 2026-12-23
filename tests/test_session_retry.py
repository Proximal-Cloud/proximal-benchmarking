import asyncio
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from bench.core.config import load_yaml
from bench.evidence.journal import Journal, reconcile
from bench.workloads.llm.sessions import main, run_level
from bench.workloads.llm.socraticbench import load_dialogues, replay_sessions


class SessionRetries(unittest.IsolatedAsyncioTestCase):
    def test_timeout_must_allow_a_retry(self):
        for timeout in ("0", "-1", "nan", "inf", "2"):
            argv = ["sessions", "--target", "test", "--retry-timeouts", "--duration", "2",
                    "--request-timeout", timeout]
            with self.subTest(timeout=timeout), patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    async def test_timeout_then_success(self):
        calls = []

        async def reply(request):
            calls.append(await request.json())
            await asyncio.sleep(.5 if len(calls) == 1 else .02)
            chunk = {"choices": [{"delta": {"content": "ok"}}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
            return web.Response(text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/chat/completions", reply)
        dialogues = load_dialogues(Path(__file__).parent / "fixtures/llm/socraticbench.json")
        async with TestServer(app) as server:
            target = {"model": "mock", "base_url": str(server.make_url("/"))}
            with tempfile.TemporaryDirectory() as folder:
                journal = Journal(Path(folder) / "result.json", {"id": "trial"})
                with journal.file:
                    level = await run_level(
                        target, {"turn_output_tokens": 5}, replay_sessions(dialogues, 1, 42),
                        warmup_s=0, warmup_turns=0, duration_s=.8, think_s=0, force_len=False,
                        extra_body={}, gpu=None, grace_s=1, slo=load_yaml("spec.yaml")["slo"],
                        journal=journal, load_id="trial/0", retry_timeouts=True, request_timeout_s=.2,
                    )
                attempts = reconcile(journal.file.name)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(level["errors"], 1)
        self.assertEqual(len(level["requests"]), len(attempts))
        for records in (attempts, level["requests"]):
            first, retry = records[:2]
            self.assertEqual(first["outcome"], "timeout")
            self.assertEqual(retry["retry_of"], first["request_id"])
            self.assertEqual(retry["outcome"], "completed")
            self.assertEqual(sum("retry_of" in r for r in records), 1)
