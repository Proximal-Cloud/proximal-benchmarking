"""Prompt generation and tokenizer calibration for tutoring sessions."""
import random
import unittest
from unittest.mock import AsyncMock, MagicMock

from bench.core.config import load_yaml
from bench.workloads.llm.conversation import Session, TextFactory
from bench.workloads.llm.sessions import calibrate_tokens_per_word


class LessonTests(unittest.TestCase):
    def test_reproducible_questions_and_approximate_budget(self):
        factory = TextFactory(1.5)
        question = factory.text(random.Random(3), 192, "a")
        self.assertEqual(question, factory.text(random.Random(3), 192, "a"))
        self.assertIn("How can I find the total", question)
        self.assertIn("Examples:", question)
        self.assertAlmostEqual(len(question.split()) * 1.5, 192, delta=18)
        self.assertNotEqual(question, factory.text(random.Random(4), 192, "a"))

    def test_history_uses_live_reply_until_compaction(self):
        profile = load_yaml("llm_targets.yaml")["profiles"]["socratic-b70-4k"]
        session = Session("a", profile, TextFactory(1.33), "Shared", 2560, random.Random(1), preseed=False)
        first, _ = session.next_messages()
        session.record_reply("How many groups?", 2752, 128)
        second, compacted = session.next_messages()
        self.assertFalse(compacted)
        self.assertEqual(first, second[:2])
        self.assertEqual(second[2]["content"], "How many groups?")
        self.assertNotEqual(first[-1], second[-1])
        session.record_reply("Try again.", 3072, 128)
        third, compacted = session.next_messages()
        self.assertTrue(compacted)
        self.assertIn("Summary of our session", third[1]["content"])
        self.assertNotIn(second[2], third)

    def test_short_corpus_keeps_the_requested_source(self):
        text = TextFactory(1, ["Water", "flows."]).text(random.Random(0), 60, "a")
        self.assertEqual(len(text.split()), 60)
        self.assertTrue(set(text.split("Reference: ")[1].split()) == {"Water", "flows."})
        with self.assertRaisesRegex(ValueError, "empty"):
            TextFactory(1, [])


class CalibrationTests(unittest.IsolatedAsyncioTestCase):
    async def calibrate(self, response, corpus=None, status=200):
        http = MagicMock()
        reply = http.post.return_value.__aenter__.return_value
        reply.status = status
        reply.json = AsyncMock(return_value=response)
        target = {"model": "tutor", "base_url": "http://localhost/v1/"}
        ratio = await calibrate_tokens_per_word(http, target, {}, corpus)
        self.assertEqual(http.post.call_args.args[0], "http://localhost/tokenize")
        return ratio, http.post.call_args.kwargs["json"]["prompt"]

    async def test_uses_varied_repeatable_text_and_actual_word_count(self):
        ratio, sample = await self.calibrate({"count": 3010})
        self.assertEqual(sample, (await self.calibrate({"count": 3010}))[1])
        self.assertGreater(len(set(sample.split())), 50)
        self.assertIn("How can I find the total", sample)
        self.assertEqual(ratio, 3010 / len(sample.split()))

    async def test_corpus_token_array_and_unavailable_endpoint(self):
        ratio, sample = await self.calibrate({"tokens": [1, 2]}, ["Water", "flows."])
        self.assertIn("Water flows.", sample)
        self.assertEqual(ratio, 2 / len(sample.split()))
        self.assertEqual((await self.calibrate({}, status=404))[0], 1.33)
