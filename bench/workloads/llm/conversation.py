"""Generate reproducible prompts and track each simulated student's conversation."""
import random

# Ordinary classroom vocabulary, so the tokenizer sees realistic English text.
WORDS = """
the a an of to in and is are was were be been for on with as by at from that this
these those it its which who what when where why how can could should would will
may might must not no yes all any some each every more most less many much few
student teacher class lesson chapter page question answer example exercise problem
solution step steps method reason idea concept rule law theory fact result value
number numbers fraction decimal ratio percent equation variable function graph
angle triangle circle square area volume length width height speed time distance
force energy mass weight motion light sound heat electric current circuit magnet
cell plant animal water air soil rock earth sun moon planet star climate weather
history river city king empire trade war peace freedom constitution government
right duty citizen village market price cost profit loss interest bank money
grammar noun verb adjective sentence paragraph essay poem story character plot
reading writing listening speaking language word words meaning letter sound
think explain describe compare contrast define calculate measure observe predict
check verify prove show find solve draw write list name identify classify
first second third next then finally because therefore however although while
if unless until since before after during between among above below inside
simple important different similar common correct wrong true false possible
large small long short high low fast slow hot cold new old early late
experiment observation hypothesis conclusion data table chart diagram model map
practice homework test exam revision notes textbook board school friend family
""".split()


class TextFactory:
    """Makes filler text of roughly N tokens, unique per tag."""

    def __init__(self, tokens_per_word: float, corpus_words: list[str] | None = None):
        self.tpw = tokens_per_word
        self.corpus = corpus_words

    def text(self, rng: random.Random, n_tokens: int, tag: str) -> str:
        n_words = max(1, int(n_tokens / self.tpw))
        if self.corpus and len(self.corpus) > n_words:
            start = rng.randrange(0, len(self.corpus) - n_words)
            body = self.corpus[start:start + n_words]
        else:
            body = [rng.choice(WORDS) for _ in range(n_words)]
        # A unique tag at the start guarantees no accidental prefix sharing.
        return f"[{tag}] " + " ".join(body)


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
                self.history.append({"role": "assistant", "content": tf.text(rng, prof["turn_output_tokens"], f"{sid}-pre{i}a")})
            self.hist_tokens = k * per_turn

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
            summary = self.tf.text(self.rng, p["summary_tokens"], f"{self.sid}-sum{self.turn}")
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
