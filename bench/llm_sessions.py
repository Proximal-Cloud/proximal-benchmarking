#!/usr/bin/env python3
"""Socratic tutoring-session benchmark for the tutor LLMs in config/llm_targets.yaml.

Why sessions and not random prompts: the spec assumes ~91% of the tutor LLM's
input (2M of 2.2M tokens/day) is served from prefix cache. That only happens if
every student shares one long system prompt and each turn re-sends that
student's growing history. Random prompts would show almost no cache hits and
overstate cost several times. So each simulated student here:

  * sends [shared system prompt] + [own history] + [new message + RAG chunk]
  * appends the reply to its history
  * when the prompt would pass `compact_at_tokens`, replaces history with an
    (uncached) summary, as a real tutor app would
  * or, with compaction off (--no-compaction, or `compaction: false` in the
    profile), keeps the whole history until the session ends after
    `turns_per_session` turns (default: turns_per_student_day), then starts a
    new session; the server's context must hold the longest session

N students run concurrently (closed loop: next turn starts when the reply ends,
plus optional think time). The run sweeps N and reports, per level:
throughput, TTFT / TPOT / end-to-end latency percentiles, the measured cache
hit rate, KV-cache pressure (preemptions) and GPU utilisation/power.

Usage (from the repo root):
  python bench/llm_sessions.py --target gemma31b-w4 --concurrency 2,4,8,16 --gpus 0
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workloads.llm.scoring import score
from evidence.journal import Journal, request, retryable
from evidence.records import digest
from common import GpuSampler, file_sha256, run_record, load_yaml, summarize, write_result  # noqa: E402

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


# ---------------------------------------------------------------- HTTP layer

def root_url(base_url: str) -> str:
    return base_url[:-3] if base_url.rstrip("/").endswith("/v1") else base_url.rstrip("/")


async def calibrate_tokens_per_word(http, target, headers) -> float:
    """Ask vLLM's /tokenize how many tokens our filler words cost."""
    sample = " ".join(random.Random(0).choice(WORDS) for _ in range(2000))
    try:
        async with http.post(root_url(target["base_url"]).rstrip("/") + "/tokenize",
                             json={"model": target["model"], "prompt": sample},
                             headers=headers, timeout=aiohttp.ClientTimeout(total=30)) as r:
            if r.status == 200:
                data = await r.json()
                count = data.get("count") or len(data.get("tokens", []))
                if count:
                    return count / 2000
    except Exception as e:  # remote APIs have no /tokenize
        print(f"[calibrate] /tokenize unavailable ({type(e).__name__}); assuming 1.33 tokens/word")
    return 1.33


async def scrape_metrics(http, target) -> dict:
    """Read vLLM's Prometheus /metrics and sum each metric across labels."""
    if not target.get("local"):
        return {}
    try:
        async with http.get(root_url(target["base_url"]).rstrip("/") + "/metrics",
                            timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status != 200:
                return {}
            text = await r.text()
    except Exception:
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            name_labels, value = line.rsplit(" ", 1)
            name = name_labels.split("{", 1)[0]
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out


def pick(metrics: dict, *needles: str):
    """First metric whose name contains all needles (names differ across vLLM versions)."""
    for k, v in metrics.items():
        if all(n in k for n in needles) and not k.endswith(("_created", "_bucket")):
            return v
    return None


async def one_turn(http, target, headers, messages, out_tokens, force_len, extra_body):
    body = {
        "model": target["model"], "messages": messages, "max_tokens": out_tokens,
        "stream": True, "stream_options": {"include_usage": True}, "temperature": 0.7,
    }
    if force_len:  # vLLM-only knobs: generate exactly out_tokens tokens
        body["ignore_eos"] = True
        body["min_tokens"] = out_tokens
    body.update(extra_body or {})
    rec = {"t_start": time.time(), "ok": False}
    t0 = time.perf_counter()
    last_chunk = gap = None
    done = False
    ttft, pieces, usage, err = None, [], None, None
    try:
        async with http.post(target["base_url"].rstrip("/") + "/chat/completions", json=body,
                             headers=headers, timeout=aiohttp.ClientTimeout(total=1800)) as r:
            if r.status != 200:
                err = f"HTTP {r.status}: {(await r.text())[:300]}"
            else:
                async for raw in r.content:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("usage"):
                        usage = obj["usage"]
                    for ch in obj.get("choices") or []:
                        d = ch.get("delta") or {}
                        c = d.get("content") or ""
                        rc = d.get("reasoning_content") or d.get("reasoning") or ""
                        if (c or rc) and ttft is None:
                            ttft = time.perf_counter() - t0
                        if c:
                            now = time.perf_counter()
                            if last_chunk is not None:
                                gap = max(gap or 0, now - last_chunk)
                            last_chunk = now
                            pieces.append(c)
    except asyncio.TimeoutError:
        err = "request_timeout"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
    e2e = time.perf_counter() - t0
    rec.update({"max_chunk_gap_s": gap, "t_end": rec["t_start"] + e2e, "e2e_s": e2e, "ttft_s": ttft, "error": err})
    if usage:
        details = usage.get("prompt_tokens_details") or {}
        rec.update({
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": details.get("cached_tokens"),
        })
    if not done and err is None:
        rec["error"] = "incomplete stream"
    if done and err is None and ttft is not None:
        rec["ok"] = True
        n = rec.get("completion_tokens") or 0
        rec["tpot_ms"] = (e2e - ttft) / (n - 1) * 1000 if n > 1 else None
    rec["reply"] = "".join(pieces)
    return rec


# ---------------------------------------------------------------- one level

def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


async def run_level(target, prof, concurrency, warmup_s, duration_s, think_s, tf,
                    system_text, system_tokens, force_len, extra_body, gpu, seed, grace_s,
                    slo, journal, load_id, warmup_turns=2, retry_timeouts=False):
    """Run one load level and measure it in steady state.

    The measured window starts only after every student has finished
    `warmup_turns` turns (capped at `warmup_s` seconds). Before that, each
    student's pre-seeded history is pushed into the prefix cache with a
    1-token request. Without both, the window is dominated by first turns
    whose history was never cached, which inflates TTFT and cost at high load.
    """
    headers = {"Content-Type": "application/json"}
    key_env = target.get("api_key_env")
    if key_env and os.environ.get(key_env):
        headers["Authorization"] = f"Bearer {os.environ[key_env]}"
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, read_bufsize=2 ** 20) as http:
        rng = random.Random(seed)
        sessions = [Session(f"c{concurrency}s{i}", prof, tf, system_text, system_tokens,
                            random.Random(rng.random()), preseed=True) for i in range(concurrency)]
        records: list[dict] = []
        samples: list[dict] = []
        turns_done = [0] * concurrency
        failure_streaks = [0] * concurrency
        endpoint_failed = asyncio.Event()
        stop = asyncio.Event()
        st = {"t_warm": None, "t_stop": None, "warm_turns_reached": False}

        # 1) prime: put each student's starting history into the prefix cache
        async def prime(s: Session):
            if s.history:
                await one_turn(http, target, headers, [s.system, *s.history, {"role": "user", "content": "ok"}],
                               1, False, extra_body)
        if prof.get("keep_history", True):
            await asyncio.gather(*[prime(s) for s in sessions])

        def finish(rec, identity):
            rec.update(identity)
            records.append(rec)
            journal.write("finished", **request(rec))

        async def worker(i: int, s: Session):
            attempt = 0
            retry_of = None
            while not stop.is_set():
                attempt += 1
                if retry_of is None:
                    msgs, compacted = s.next_messages()
                identity = dict(session=s.sid, attempt=attempt,
                                request_id=f"{load_id}/{s.sid}/{attempt}")
                if retry_of:
                    identity["retry_of"] = retry_of
                start = time.time()
                journal.write("started", load_id=load_id, t_start=start, **identity)
                try:
                    rec = await one_turn(http, target, headers, msgs, prof["turn_output_tokens"], force_len, extra_body)
                except asyncio.CancelledError:
                    finish({"ok": False, "error": "drain_timeout", "t_start": start, "t_end": time.time()}, identity)
                    raise
                rec["compacted"] = compacted
                reply = rec.pop("reply", "")
                if rec["ok"] and st["t_warm"] is not None and len(samples) < 5:   # for the detailed-results page
                    samples.append({"student": s.sid, "turn": s.turn, "input": msgs[-1]["content"][:600],
                                    "output": reply[:1500], "ttft_s": rec.get("ttft_s"),
                                    "prompt_tokens": rec.get("prompt_tokens"), "completion_tokens": rec.get("completion_tokens")})
                finish(rec, identity)
                retry_of = identity["request_id"] if retry_timeouts and retryable(rec) else None
                if not rec["ok"]:
                    failure_streaks[i] += 1
                    if min(failure_streaks) >= 3:
                        endpoint_failed.set()
                        stop.set()
                        break
                    await asyncio.sleep(1)
                    continue
                failure_streaks[i] = 0
                s.record_reply(reply, rec.get("prompt_tokens"), rec.get("completion_tokens"))
                turns_done[i] += 1
                if think_s > 0 and not stop.is_set():
                    await asyncio.sleep(s.rng.expovariate(1.0 / think_s))

        gauges: list[dict] = []

        async def gauge_loop():
            while not stop.is_set():
                if st["t_warm"] is not None:
                    gauges.append(await scrape_metrics(http, target))
                await asyncio.sleep(2)

        tasks = [asyncio.create_task(worker(i, s)) for i, s in enumerate(sessions)]
        gtask = asyncio.create_task(gauge_loop())
        # 2) warm-up: wait until every student has done `warmup_turns` turns
        t_begin = time.time()
        while not endpoint_failed.is_set() and min(turns_done) < warmup_turns and time.time() - t_begin < warmup_s:
            await asyncio.sleep(0.5)
        st["warm_turns_reached"] = min(turns_done) >= warmup_turns
        m0 = await scrape_metrics(http, target)
        t_warm = st["t_warm"] = time.time()
        journal.write("window_start", load_id=load_id, at=t_warm, clients=concurrency)
        # 3) measure
        try:
            await asyncio.wait_for(endpoint_failed.wait(), timeout=duration_s)
        except asyncio.TimeoutError:
            pass
        t_stop = time.time()
        journal.write("window_end", load_id=load_id, at=t_stop)
        stop.set()
        snapshot = asyncio.create_task(scrape_metrics(http, target))
        done, pending = await asyncio.wait(tasks, timeout=grace_s)
        for t in pending:
            t.cancel()
        gtask.cancel()
        await asyncio.gather(*tasks, gtask, return_exceptions=True)
        m1 = await snapshot
        warmup_used = t_warm - t_begin

    # ---- aggregate the measurement window [t_warm, t_stop]
    W = max(1e-9, t_stop - t_warm)
    ok = [r for r in records if r["ok"]]
    cohort = [r for r in records if t_warm <= r["t_start"] < t_stop]
    in_win = [r for r in cohort if r["ok"]]
    requests = [request(r) for r in cohort]
    evidence = score(requests, concurrency, W, slo, available=not endpoint_failed.is_set(),
                     warm=True if st["warm_turns_reached"] else None)
    errors = len(cohort) - len(in_win)
    out_tok = prompt_tok = uncached_tok = turns = 0.0
    for r in ok:
        dec0 = r["t_start"] + (r["ttft_s"] or 0)
        frac_dec = overlap(dec0, r["t_end"], t_warm, t_stop) / max(1e-9, r["t_end"] - dec0)
        frac_pre = overlap(r["t_start"], dec0, t_warm, t_stop) / max(1e-9, dec0 - r["t_start"])
        out_tok += (r.get("completion_tokens") or 0) * frac_dec
        prompt_tok += (r.get("prompt_tokens") or 0) * frac_pre
        uncached_tok += ((r.get("prompt_tokens") or 0) - (r.get("cached_tokens") or 0)) * frac_pre
        turns += overlap(r["t_start"], r["t_end"], t_warm, t_stop) / max(1e-9, r["t_end"] - r["t_start"])

    sum_prompt = sum(r.get("prompt_tokens") or 0 for r in in_win)
    sum_cached = sum(r.get("cached_tokens") or 0 for r in in_win)
    have_cached = any(r.get("cached_tokens") is not None for r in in_win)

    q_d = (pick(m1, "prefix_cache_queries") or 0) - (pick(m0, "prefix_cache_queries") or 0)
    h_d = (pick(m1, "prefix_cache_hits") or 0) - (pick(m0, "prefix_cache_hits") or 0)
    pre_start = pick(m0, "num_preemptions")
    pre_end = pick(m1, "num_preemptions")
    kv_vals = [v for g in gauges for v in [pick(g, "kv_cache_usage") or pick(g, "cache_usage_perc")] if v is not None]
    waiting = [pick(g, "num_requests_waiting") for g in gauges if pick(g, "num_requests_waiting") is not None]

    level = {
        "measurement": evidence,
        "requests": requests,
        "concurrency": concurrency,
        "window_s": W,
        "warmup_s_used": warmup_used,
        "warmup_turns_reached": st["warm_turns_reached"],
        "turns_per_student_in_window": len(in_win) / concurrency,
        "turns_completed_in_window": len(in_win),
        "turns_per_s": turns / W,
        "output_tok_per_s": out_tok / W,
        "prompt_tok_per_s": prompt_tok / W,
        "uncached_prompt_tok_per_s": uncached_tok / W if have_cached else None,
        "per_stream_output_tok_per_s": summarize([(r["completion_tokens"] or 0) / max(1e-9, r["e2e_s"] - r["ttft_s"]) for r in in_win if r.get("completion_tokens")]),
        "ttft_s": summarize([r["ttft_s"] for r in in_win]),
        "tpot_ms": summarize([r.get("tpot_ms") for r in in_win]),
        "e2e_s": summarize([r["e2e_s"] for r in in_win]),
        "mix_per_turn": {
            "prompt_tokens": summarize([r.get("prompt_tokens") for r in in_win]).get("mean"),
            "cached_tokens": summarize([r.get("cached_tokens") for r in in_win]).get("mean") if have_cached else None,
            "completion_tokens": summarize([r.get("completion_tokens") for r in in_win]).get("mean"),
            "compaction_share": (sum(1 for r in in_win if r.get("compacted")) / len(in_win)) if in_win else None,
        },
        "cache_hit_rate_usage": (sum_cached / sum_prompt) if (have_cached and sum_prompt) else None,
        "cache_hit_rate_metrics": (h_d / q_d) if q_d else None,
        "preemptions": pre_end - pre_start if pre_end is not None and pre_start is not None else None,
        "kv_cache_usage_max": max(kv_vals) if kv_vals else None,
        "requests_waiting_max": max(waiting) if waiting else None,
        "endpoint_failed": endpoint_failed.is_set(),
        "errors": errors,
        "error_samples": list({r["error"] for r in records if r["error"]})[:3],
        "gpu": gpu.window(t_warm, t_stop) if gpu else None,
        "samples": samples,
    }
    return level


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


async def main_async(a):
    targets = load_yaml("llm_targets.yaml")
    spec = load_yaml("spec.yaml")
    slo = spec["slo"]
    run = run_record(a.profile, {k: v for k, v in slo.items() if k.startswith("llm_")},
                     {"concurrency": a.concurrency, "duration_s": a.duration, "warmup_cap_s": a.warmup,
                      "warmup_turns": a.warmup_turns, "grace_s": a.grace, "stop_on_slo": a.stop_on_slo,
                      "retry_timeouts": a.retry_timeouts})
    target = targets["models"][a.target]
    prof = dict(targets["profiles"][a.profile])
    for k in ("system_prompt_tokens", "turn_new_input_tokens", "turn_output_tokens", "compact_at_tokens"):
        v = getattr(a, k)
        if v is not None:
            prof[k] = v
    if a.base_url:
        target["base_url"] = a.base_url
    if a.gpu_count is not None:
        target["gpus"] = a.gpu_count
    if a.think_time is None:   # profiles may set the pause between turns (think_time_s)
        a.think_time = float(prof.get("think_time_s", 0.0))
    if a.compaction is not None:
        prof["compaction"] = a.compaction
    prof["compaction"] = bool(prof.get("compaction", True))
    if not prof["compaction"]:
        n = int(prof.get("turns_per_session") or prof.get("turns_per_student_day") or 1)
        longest = (prof["system_prompt_tokens"] + (n - 1) * (prof["turn_new_input_tokens"] + prof["turn_output_tokens"])
                   + prof["turn_new_input_tokens"] + prof["turn_output_tokens"])
        print(f"[compaction] off: history kept for {n} turns per session; the last turn needs ~{longest:,} tokens of context")
    force_len = target.get("local", False) if a.force_len is None else a.force_len
    extra_body = json.loads(a.extra_body) if a.extra_body else {}

    headers = {"Content-Type": "application/json"}
    if target.get("api_key_env") and os.environ.get(target["api_key_env"]):
        headers["Authorization"] = f"Bearer {os.environ[target['api_key_env']]}"
    async with aiohttp.ClientSession() as http:
        tpw = await calibrate_tokens_per_word(http, target, headers)
    print(f"[calibrate] {tpw:.3f} tokens per filler word")

    corpus = None
    if a.corpus:
        corpus = Path(a.corpus).read_text(encoding="utf-8", errors="ignore").split()
    tf = TextFactory(tpw, corpus)
    # One system prompt, identical for every student and every level.
    system_text = ("You are a patient Socratic tutor. Never hand out final answers; ask guiding questions. "
                   + tf.text(random.Random(12345), prof["system_prompt_tokens"], "SYSTEM-PROMPT-v1"))

    out = a.out or f"results/{a.profile}_{a.target}.json"
    run.update(devices=a.gpus, model_revision=os.getenv("GEMMA_REVISION") if a.target=="gemma31b-w4" else None,
               serving=json.loads(os.environ.get("BENCH_SERVING", "{}")),
               input_origin=run["input_origin"] or ("corpus" if a.corpus else "generated"),
               workload_sha256=digest([prof, a.seed, force_len, a.think_time, extra_body,
                                       file_sha256(a.corpus) if a.corpus else WORDS, system_text]),
               seed=a.seed)
    journal = Journal(out, run)
    gpu = GpuSampler(a.gpus.split(",") if a.gpus else None).start()
    levels = []
    concurrencies = [int(value) for value in a.concurrency.split(",")]
    try:
        for c in concurrencies:
            print(f"\n=== {a.profile}:{a.target}  concurrency={c}  warmup={a.warmup}s  window={a.duration}s ===")
            lv = await run_level(target, prof, c, a.warmup, a.duration, a.think_time, tf, system_text,
                                 prof["system_prompt_tokens"], force_len, extra_body, gpu, a.seed + c, a.grace,
                                 slo=slo, warmup_turns=a.warmup_turns, journal=journal, retry_timeouts=a.retry_timeouts,
                                 load_id=f"{run['id']}/{len(levels)}")
            levels.append(lv)
            print(f"  warm-up {lv['warmup_s_used']:.0f}s ({'ok' if lv['warmup_turns_reached'] else 'CAPPED before every student finished its warm-up turns'}), "
                  f"{lv['turns_per_student_in_window']:.1f} measured turns per student")
            if lv["turns_per_student_in_window"] < 2:
                print("  WARNING: under 2 measured turns per student; raise --duration for a stable number.")
            print(f"  out tok/s {fmt(lv['output_tok_per_s'],0)} | turns/s {fmt(lv['turns_per_s'],3)} | "
                  f"TTFT p95 {fmt(lv['ttft_s'].get('p95'))}s | TPOT p95 {fmt(lv['tpot_ms'].get('p95'),1)}ms | "
                  f"cache hit {fmt(lv['cache_hit_rate_usage'] or lv['cache_hit_rate_metrics'],3)} | "
                  f"preempt {fmt(lv['preemptions'])} | errors {lv['errors']}")
            t95, p95 = lv["ttft_s"].get("p95"), lv["tpot_ms"].get("p95")
            if a.stop_on_slo and t95 and p95 and (t95 > 3 * slo["llm_ttft_p95_s"] or p95 > 3 * slo["llm_tpot_p95_ms"]):
                print("  latency is >3x the SLO; stopping the sweep (higher load only gets worse).")
                break
            if lv["endpoint_failed"] or (lv["errors"] and lv["turns_completed_in_window"] == 0):
                print("  endpoint failed or no turn completed; stopping. First errors:", lv["error_samples"])
                break
    finally:
        journal.file.close()
        gpu.stop()
    write_result(out, {
        "bench": "llm_sessions", "run": run, "seed": a.seed, "profile_name": a.profile, "target_name": a.target,
        "target": {k: v for k, v in target.items() if k != "api_key_env"},
        "profile": prof, "tokens_per_word": tpw, "force_output_length": force_len,
        "think_time_s": a.think_time, "levels": levels,
        "measurements": [lv["measurement"] for lv in levels],
    })
    failed_endpoint = any(level["endpoint_failed"] for level in levels)
    incomplete = len(levels) != len(concurrencies) or any(
        level["errors"] and not level["turns_completed_in_window"] for level in levels
    )
    if failed_endpoint or not any(lv["turns_completed_in_window"] for lv in levels) or (not a.stop_on_slo and incomplete):
        raise SystemExit("Socratic sweep did not complete successfully")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="socratic", help="session shape under profiles: in config/llm_targets.yaml")
    ap.add_argument("--target", required=True, help="model name under models: in config/llm_targets.yaml")
    ap.add_argument("--concurrency", default="1,2,4,8,16,32", help="comma list of simultaneous students")
    ap.add_argument("--duration", type=float, default=300, help="measured seconds per level")
    ap.add_argument("--warmup", type=float, default=1200, help="max unmeasured seconds per level (safety cap)")
    ap.add_argument("--warmup-turns", type=int, default=2, help="turns every student completes before measuring")
    ap.add_argument("--retry-timeouts", action="store_true", help="retry each timed-out turn once and count both attempts")
    ap.add_argument("--grace", type=float, default=180, help="seconds to let in-flight turns finish")
    ap.add_argument("--think-time", type=float, default=None, help="mean seconds a student pauses between turns (default: the profile's think_time_s, else 0)")
    ap.add_argument("--gpus", default=None, help="GPU indices to sample, e.g. 0 or 1,2")
    ap.add_argument("--base-url", default=None, help="override the target's base_url")
    ap.add_argument("--gpu-count", type=int, default=None, help="override how many GPUs the deployment uses (for cost)")
    ap.add_argument("--corpus", default=None, help="text file (e.g. textbook chapters) to sample RAG text from")
    ap.add_argument("--extra-body", default=None, help='JSON merged into each request, e.g. \'{"chat_template_kwargs":{"enable_thinking":false}}\'')
    ap.add_argument("--force-len", dest="force_len", action="store_true", default=None, help="force exact output length (vLLM only)")
    ap.add_argument("--no-force-len", dest="force_len", action="store_false")
    ap.add_argument("--stop-on-slo", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compaction", action=argparse.BooleanOptionalAction, default=None,
                    help="summarise history at compact_at_tokens (default: the profile's `compaction`, else on)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    for k in ("system_prompt_tokens", "turn_new_input_tokens", "turn_output_tokens", "compact_at_tokens"):
        ap.add_argument("--" + k.replace("_", "-"), dest=k, type=int, default=None, help="override profile value")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
