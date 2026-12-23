"""Socratic tutoring-session benchmark for the tutor LLMs in config/llm_targets.yaml.

Use --socraticbench PATH to replay recorded student and teacher histories
instead of generating sessions. Each request ends just before a teacher reply.

For generated sessions, the spec assumes ~91% of the tutor LLM's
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
  python -m bench.workloads.llm.sessions --target gemma31b-w4 --concurrency 2,4,8,16 --gpus 0
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import time
from pathlib import Path

import aiohttp

from bench.core.config import load_yaml
from bench.core.hardware import GpuSampler
from bench.core.metrics import summarize
from bench.evidence.journal import Journal, request, retryable
from bench.evidence.records import digest, file_sha256, run_record, write_result
from bench.workloads.llm.conversation import LESSON_VERSION, Session, TextFactory, calibration_sample
from bench.workloads.llm.scoring import score
from bench.workloads.llm.socraticbench import ReplaySession, load_dialogues, replay_sessions

# ---------------------------------------------------------------- HTTP layer

def root_url(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def request_headers(target):
    headers = {"Content-Type": "application/json"}
    key_env = target.get("api_key_env")
    if key_env and os.environ.get(key_env):
        headers["Authorization"] = f"Bearer {os.environ[key_env]}"
    return headers


async def calibrate_tokens_per_word(http, target, headers, corpus_words=None) -> float:
    """Estimate the cost of the actual prompt source before starting the clock."""
    sample = calibration_sample(corpus_words)
    try:
        async with http.post(root_url(target["base_url"]).rstrip("/") + "/tokenize",
                             json={"model": target["model"], "prompt": sample},
                             headers=headers, timeout=aiohttp.ClientTimeout(total=30)) as r:
            if r.status == 200:
                data = await r.json()
                count = data.get("count") or len(data.get("tokens", []))
                if isinstance(count, int) and count > 0:
                    return count / len(sample.split())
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
                             headers=headers) as r:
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
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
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


async def run_level(target, prof, sessions, warmup_s, duration_s, think_s,
                    force_len, extra_body, gpu, grace_s,
                    slo, journal, load_id, warmup_turns=2, retry_timeouts=False, request_timeout_s=1800):
    """Run one load level and measure it in steady state.

    The measured window starts only after every student has finished
    `warmup_turns` turns (capped at `warmup_s` seconds). Before that, each
    student's pre-seeded history is pushed into the prefix cache with a
    1-token request. Without both, the window is dominated by first turns
    whose history was never cached, which inflates TTFT and cost at high load.
    """
    headers = request_headers(target)
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=request_timeout_s, ceil_threshold=math.inf)
    async with aiohttp.ClientSession(connector=conn, read_bufsize=2 ** 20, timeout=timeout) as http:
        concurrency = len(sessions)
        records: list[dict] = []
        samples: list[dict] = []
        turns_done = [0] * concurrency
        failure_streaks = [0] * concurrency
        endpoint_failed = asyncio.Event()
        stop = asyncio.Event()
        st = {"t_warm": None, "t_stop": None, "warm_turns_reached": False}

        # 1) prime: put each student's starting history into the prefix cache
        await asyncio.gather(*(one_turn(http, target, headers, messages, 1, False, extra_body)
                               for s in sessions if (messages := s.prime_messages())))

        def finish(rec, identity):
            rec.update(identity)
            records.append(rec)
            journal.write("finished", **request(rec))

        async def worker(i: int, s: Session | ReplaySession):
            attempt = 0
            retry_of = None
            while not stop.is_set():
                attempt += 1
                if retry_of is None:
                    msgs, compacted = s.next_messages()
                identity = dict(session=s.sid, attempt=attempt,
                                request_id=f"{load_id}/{s.sid}/{attempt}")
                if isinstance(s, ReplaySession):
                    identity.update(episode=s.episode, source_index=s.source_index, source_turn=s.turn)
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
                    if not retry_of:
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
                      "retry_timeouts": a.retry_timeouts, "request_timeout_s": a.request_timeout,
                      "max_retries_per_turn": int(a.retry_timeouts)})
    target = targets["models"][a.target]
    prof = ({"turn_output_tokens": 256, "compaction": False} if a.socraticbench
            else dict(targets["profiles"][a.profile]))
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
    if not prof["compaction"] and not a.socraticbench:
        n = int(prof.get("turns_per_session") or prof.get("turns_per_student_day") or 1)
        longest = (prof["system_prompt_tokens"] + (n - 1) * (prof["turn_new_input_tokens"] + prof["turn_output_tokens"])
                   + prof["turn_new_input_tokens"] + prof["turn_output_tokens"])
        print(f"[compaction] off: history kept for {n} turns per session; the last turn needs ~{longest:,} tokens of context")
    force_len = (target.get("local", False) and not a.socraticbench) if a.force_len is None else a.force_len
    extra_body = json.loads(a.extra_body) if a.extra_body else {}

    if a.socraticbench:
        dialogues = load_dialogues(a.socraticbench)
        tpw = None
        origin = "socraticbench"
        source = ["socraticbench-v1", digest(dialogues)]
        print(f"[replay] {len(dialogues)} SocraticBench dialogues, {sum(map(len, dialogues))} teacher turns")

        def make_sessions(count, seed):
            return replay_sessions(dialogues, count, seed)
    else:
        corpus = Path(a.corpus).read_text(encoding="utf-8").split() if a.corpus else None
        async with aiohttp.ClientSession() as http:
            tpw = await calibrate_tokens_per_word(http, target, request_headers(target), corpus)
        print(f"[calibrate] {tpw:.3f} tokens per word")
        tf = TextFactory(tpw, corpus)
        system_text = tf.text(random.Random(12345), prof["system_prompt_tokens"], "SYSTEM-PROMPT-v2", "system")
        origin = "corpus" if a.corpus else "generated"
        source = [LESSON_VERSION, system_text]

        def make_sessions(count, seed):
            rng = random.Random(seed)
            return [Session(f"c{count}s{i}", prof, tf, system_text, prof["system_prompt_tokens"],
                            random.Random(rng.random())) for i in range(count)]

    if a.socraticbench or a.corpus:
        run["dataset_sha256"] = file_sha256(a.socraticbench or a.corpus)
        source.append(run["dataset_sha256"])
    out = a.out or f"results/{a.profile}_{a.target}.json"
    run.update(devices=a.gpus, model_revision=os.getenv("GEMMA_REVISION") if a.target=="gemma31b-w4" else None,
               serving=json.loads(os.environ.get("BENCH_SERVING", "{}")),
               input_origin=run["input_origin"] or origin,
               workload_sha256=digest([prof, a.seed, force_len, a.think_time, extra_body, source]),
               seed=a.seed)
    journal = Journal(out, run)
    gpu = GpuSampler(a.gpus.split(",") if a.gpus else None).start()
    levels = []
    concurrencies = [int(value) for value in a.concurrency.split(",")]
    try:
        for c in concurrencies:
            print(f"\n=== {a.profile}:{a.target}  concurrency={c}  warmup={a.warmup}s  window={a.duration}s ===")
            lv = await run_level(target, prof, make_sessions(c, a.seed + c), a.warmup, a.duration, a.think_time,
                                 force_len, extra_body, gpu, a.grace,
                                 slo=slo, warmup_turns=a.warmup_turns, journal=journal, retry_timeouts=a.retry_timeouts,
                                 request_timeout_s=a.request_timeout, load_id=f"{run['id']}/{len(levels)}")
            levels.append(lv)
            print(f"  warm-up {lv['warmup_s_used']:.0f}s ({'ok' if lv['warmup_turns_reached'] else 'CAPPED before every student finished its warm-up turns'}), "
                  f"{lv['turns_per_student_in_window']:.1f} measured turns per student")
            if a.socraticbench:
                print(f"  {lv['measurement']['unique_inputs']} distinct prompts in {len(lv['requests'])} attempts")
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
        "dataset": origin if a.socraticbench or a.corpus else LESSON_VERSION,
        "dataset_sha256": run.get("dataset_sha256"),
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
    ap.add_argument("--profile", help="session shape under profiles: in config/llm_targets.yaml")
    ap.add_argument("--target", required=True, help="model name under models: in config/llm_targets.yaml")
    ap.add_argument("--concurrency", default="1,2,4,8,16,32", help="comma list of simultaneous students")
    ap.add_argument("--duration", type=float, default=300, help="measured seconds per level")
    ap.add_argument("--warmup", type=float, default=1200, help="max unmeasured seconds per level (safety cap)")
    ap.add_argument("--warmup-turns", type=int, default=2, help="turns every student completes before measuring")
    ap.add_argument("--request-timeout", type=float, help="seconds per request (default 1800, or the smaller of 60 and half the window with retries)")
    ap.add_argument("--retry-timeouts", action="store_true", help="retry each timed-out turn once and count both attempts")
    ap.add_argument("--grace", type=float, default=180, help="seconds to let in-flight turns finish")
    ap.add_argument("--think-time", type=float, default=None, help="mean seconds a student pauses between turns (default: the profile's think_time_s, else 0)")
    ap.add_argument("--gpus", default=None, help="GPU indices to sample, e.g. 0 or 1,2")
    ap.add_argument("--base-url", default=None, help="override the target's base_url")
    ap.add_argument("--gpu-count", type=int, default=None, help="override how many GPUs the deployment uses (for cost)")
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--corpus", type=Path, help="UTF-8 reference text for generated reading exercises")
    inputs.add_argument("--socraticbench", type=Path, help="replay SocraticBench human-eval JSON (default reply cap 256)")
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
    args = ap.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        ap.error("--duration must be finite and positive")
    if args.request_timeout is None:
        args.request_timeout = min(60, args.duration / 2) if args.retry_timeouts else 1800
    if not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        ap.error("--request-timeout must be finite and positive")
    if args.retry_timeouts and args.request_timeout >= args.duration:
        ap.error("--request-timeout must be shorter than --duration to allow retries")
    if args.socraticbench:
        if any(value is not None for value in (args.profile, args.system_prompt_tokens, args.turn_new_input_tokens,
                                               args.compact_at_tokens, args.compaction)):
            ap.error("--socraticbench uses recorded inputs and cannot use profile, input length or compaction settings")
        args.profile = "socraticbench"
    else:
        args.profile = args.profile or "socratic"
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
