"""SocraticBench format checks using original, short fixture dialogues."""
import json
import tempfile
import unittest
from pathlib import Path

from bench.workloads.llm.socraticbench import load_dialogues, replay_sessions

FIXTURE = Path(__file__).parent / "fixtures" / "llm" / "socraticbench.json"


class ReplayTests(unittest.TestCase):
    def test_only_past_messages_are_visible(self):
        first, other = load_dialogues(FIXTURE)
        self.assertEqual([p["id"] for p in first + other], ["0/1", "0/2", "1/1"])
        self.assertEqual([m["role"] for m in first[0]["messages"]], ["system", "user"])
        self.assertIn("A shadow forms", first[0]["messages"][0]["content"])
        self.assertNotIn("between the sunlight", str(first[0]))
        self.assertIn("between the sunlight", first[1]["messages"][2]["content"])
        self.assertNotIn("if the leaves move", str(first[1]))
        self.assertNotIn("bright spots", str(first))

    def test_clients_have_repeatable_distinct_dialogues_and_reset(self):
        dialogues = load_dialogues(FIXTURE)
        clients = replay_sessions(dialogues, 2, 42)
        self.assertEqual([s.current for s in clients], [s.current for s in replay_sessions(dialogues, 2, 42)])
        self.assertNotEqual(clients[0].current, clients[1].current)
        session = next(s for s in clients if len(s.current) == 2)
        first, _ = session.next_messages()
        session.record_reply("Model output", 32, 16)
        second, _ = session.next_messages()
        self.assertNotIn("Model output", str(second))
        self.assertEqual(second[:2], first)
        self.assertEqual(session.next_messages()[0], first)
        self.assertEqual((session.episode, session.turn), (1, 1))

    def test_malformed_inputs_fail_before_inference(self):
        data = json.loads(FIXTURE.read_text())
        row = data["evaluations"][0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            for rows in ([], [row, row], [{}], [dict(row, interaction={})]):
                path.write_text(json.dumps({"evaluations": rows}))
                with self.assertRaises(ValueError):
                    load_dialogues(path)
            row["interaction"]["chat_history"][1]["role"] = "Student"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Expected Teacher"):
                load_dialogues(path)
