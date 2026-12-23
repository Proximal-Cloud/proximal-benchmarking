"""Generate reproducible prompts and track each simulated student's conversation."""
import random

TUTOR = "You are a patient Socratic tutor. Ask guiding questions and let the student find the answer."
LESSON_VERSION = "equal-groups-v1"

# Original practice problems about equal groups. Vary the quantities and setting
# while keeping a single skill across questions, hints and prior turns.
SETTINGS = (("shelves", "books"), ("rows", "seats"), ("bags", "marbles"),
            ("boxes", "pencils"), ("teams", "players"), ("trays", "cups"))


def example(rng: random.Random) -> str:
    groups, size = rng.randint(2, 30), rng.randint(2, 24)
    unit, item = rng.choice(SETTINGS)
    total = groups * size
    return rng.choice((
        f"A class has {groups} {unit} with {size} {item} each. "
        f"Multiplying {groups} by {size} gives {total} {item} in all.",
        f"Share {total} {item} equally among {groups} {unit}. "
        f"Divide {total} by {groups} to get {size} per group.",
        f"Arrange {total} {item} in {groups} equal groups of {size}. "
        f"Adding another group would bring the total to {total + size}.",
    ))


class TextFactory:
    """Fit complete questions and reference examples to approximate token budgets."""

    def __init__(self, tokens_per_word: float, corpus_words: list[str] | None = None):
        if corpus_words == []:
            raise ValueError("The reference corpus is empty")
        self.tpw = tokens_per_word
        self.corpus = corpus_words

    def text(self, rng: random.Random, n_tokens: int, tag: str, role: str = "user") -> str:
        if role == "system":
            lead = TUTOR + " Use the reference material for practice."
        elif role == "summary":
            lead = "We reviewed the reference material and practiced explaining each step."
        elif role == "assistant":
            lead = ("Which detail in the passage supports your reasoning?" if self.corpus else
                    "Which number counts the groups? What does the other number tell you?")
        elif self.corpus:
            lead = "Can you help me identify the main idea of this passage and explain the evidence?"
        else:
            unit, item = rng.choice(SETTINGS)
            groups, size = rng.randint(2, 30), rng.randint(2, 24)
            lead = (f"I have {groups} {unit} with {size} {item} each. "
                    f"How can I find the total number of {item}?")

        # Keep only the system prefix common across students.
        parts = [f"[{tag}] {lead}"]
        remaining = int(n_tokens / self.tpw) - len(parts[0].split()) - 1
        if remaining > 0 and self.corpus:
            start = rng.randrange(max(1, len(self.corpus) - remaining + 1))
            words = self.corpus[start:start + remaining]
            if len(words) < remaining:
                words = (words * (1 + remaining // len(words)))[:remaining]
            parts.append("Reference: " + " ".join(words))
        elif remaining > 0:
            examples = []
            while remaining > 0:
                line = example(rng)
                size = len(line.split())
                if size > 2 * remaining:
                    break
                examples.append(line)
                remaining -= size
            if examples:
                parts.append("Examples: " + " ".join(examples))
        return "\n".join(parts)


def calibration_sample(corpus_words=None) -> str:
    """Use the same text generator as the run, with an independent, fixed seed."""
    factory = TextFactory(1.0, corpus_words)
    rng = random.Random(0)
    return "\n".join(factory.text(rng, 400, f"sample-{i}", role)
                     for i, role in enumerate(("system", "user", "assistant", "user", "summary")))


class Session:
    """One simulated student's conversation state."""

    def __init__(self, sid: str, prof: dict, tf: TextFactory, system_text: str,
                 system_tokens: int, rng: random.Random, preseed: bool = True):
        self.sid, self.p, self.tf, self.rng = sid, prof, tf, rng
        self.system = {"role": "system", "content": system_text}
        self.system_tokens = system_tokens
        self.history: list[dict] = []
        self.hist_tokens = 0
        self.turn = 0
        self.keep = prof.get("keep_history", True)
        self.compact = prof.get("compaction", True)
        self.session_turns = int(prof.get("turns_per_session") or prof.get("turns_per_student_day") or 1)
        self.session_turn = 0          # turns into the current session (used without compaction)
        if preseed and self.keep:
            # Start each student at a random point in its compaction cycle (or session) so the
            # measured window sees a steady-state mix of short and long histories.
            per_turn = prof["turn_new_input_tokens"] + prof["turn_output_tokens"]
            if self.compact:
                room = prof["compact_at_tokens"] - system_tokens - prof["turn_new_input_tokens"]
                k = rng.randrange(0, max(1, room // per_turn))
            else:
                k = rng.randrange(0, self.session_turns)
                self.session_turn = k
            for i in range(k):
                self.history.append({"role": "user", "content": tf.text(rng, prof["turn_new_input_tokens"], f"{sid}-pre{i}u")})
                self.history.append({"role": "assistant", "content": tf.text(rng, prof["turn_output_tokens"], f"{sid}-pre{i}a", "assistant")})
            self.hist_tokens = k * per_turn

    def prime_messages(self):
        if self.history:
            return [self.system, *self.history, {"role": "user", "content": "ok"}]
        return None

    def next_messages(self) -> tuple[list[dict], bool]:
        p = self.p
        self.turn += 1
        compacted = False
        if not self.keep:
            self.history, self.hist_tokens = [], 0
        elif not self.compact:
            if self.session_turn >= self.session_turns:      # session over: the next one starts empty
                self.history, self.hist_tokens, self.session_turn = [], 0, 0
            self.session_turn += 1
        elif self.system_tokens + self.hist_tokens + p["turn_new_input_tokens"] > p["compact_at_tokens"]:
            summary = self.tf.text(self.rng, p["summary_tokens"], f"{self.sid}-sum{self.turn}", "summary")
            self.history = [{"role": "user", "content": "Summary of our session so far: " + summary},
                            {"role": "assistant", "content": "Understood. Let's continue."}]
            self.hist_tokens = p["summary_tokens"] + 10
            compacted = True
        self._pending_user = {"role": "user",
                              "content": self.tf.text(self.rng, p["turn_new_input_tokens"], f"{self.sid}-t{self.turn}")}
        return [self.system, *self.history, self._pending_user], compacted

    def record_reply(self, reply_text: str, prompt_tokens: int | None, out_tokens: int | None):
        if not self.keep:
            return
        self.history.append(self._pending_user)
        self.history.append({"role": "assistant", "content": reply_text or "(reply)"})
        if prompt_tokens is not None and out_tokens is not None:
            self.hist_tokens = max(0, prompt_tokens - self.system_tokens) + out_tokens
        else:
            self.hist_tokens += self.p["turn_new_input_tokens"] + self.p["turn_output_tokens"]
