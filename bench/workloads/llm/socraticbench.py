"""Read SocraticBench human-eval transcripts for fixed-history next-reply tests."""
import json
import random
from itertools import cycle
from pathlib import Path

from bench.workloads.llm.conversation import TUTOR


def load_dialogues(path: Path) -> list[list[dict]]:
    """Return one prompt per recorded teacher reply, with no future turns or labels."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("evaluations") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected SocraticBench JSON with a nonempty evaluations list")
    dialogues = []
    seen = set()
    for index, row in enumerate(rows):
        try:
            key = row["id"]
            interaction = row["interaction"]
            source = interaction["seed"]["source_content"]
            history = interaction["chat_history"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing SocraticBench fields in evaluation {index}") from exc
        if type(key) not in (str, int) or not str(key).strip() or str(key) in seen:
            raise ValueError(f"Invalid or duplicate evaluation id at index {index}")
        seen.add(str(key))
        if not isinstance(source, str) or not source.strip() or not isinstance(history, list) or len(history) < 2:
            raise ValueError(f"Expected reference text and a student-teacher pair in evaluation {index}")
        messages = [{"role": "system", "content": f"{TUTOR}\n\nReference material:\n{source}"}]
        prompts = []
        for i, turn in enumerate(history):
            expected = "Teacher" if i % 2 else "Student"
            content = turn.get("content") if isinstance(turn, dict) else None
            if not isinstance(content, str) or not content.strip() or turn.get("role") != expected:
                raise ValueError(f"Expected {expected} text in evaluation {index}, turn {i + 1}")
            if expected == "Teacher":
                prompts.append({"id": f"{key}/{len(prompts) + 1}", "messages": messages.copy()})
            messages.append({"role": "assistant" if i % 2 else "user", "content": content})
        dialogues.append(prompts)
    return dialogues


class ReplaySession:
    """Each client cycles through its own ordered partition of complete dialogues."""

    def __init__(self, sid, dialogues, rng):
        self.sid = sid
        self.rng = rng
        self.dialogues = cycle(dialogues)
        self.source_index, self.current = next(self.dialogues)
        self.turn = 0
        self.episode = 0

    def prime_messages(self):
        return None

    def next_messages(self):
        if self.turn == len(self.current):
            self.source_index, self.current = next(self.dialogues)
            self.turn = 0
            self.episode += 1
        prompt = self.current[self.turn]
        self.turn += 1
        return prompt["messages"], False

    def record_reply(self, reply_text, prompt_tokens, out_tokens):
        # The next student answered the recorded teacher, so keep that exact history.
        pass


def replay_sessions(dialogues, concurrency, seed):
    rng = random.Random(seed)
    ordered = rng.sample(list(enumerate(dialogues)), len(dialogues))
    return [ReplaySession(f"c{concurrency}s{i}", ordered[i % len(ordered)::concurrency],
                          random.Random(rng.random())) for i in range(concurrency)]
