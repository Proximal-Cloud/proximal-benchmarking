"""Measure concurrent TTS requests through receipt of decoded 24 kHz audio."""

import argparse
import asyncio
import json
import math
import random
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path

from bench.core.config import load_yaml, resolve_model_dir
from bench.core.hardware import GpuSampler
from bench.core.metrics import summarize
from bench.evidence.records import file_sha256, publish_traces, run_record, write_result
from bench.workloads.tts.inputs import Prompt, playback, speech_onset, workload
from bench.workloads.tts.scoring import meets_speed, usable

SAMPLE_RATE = 24_000
TOKENS_PER_FRAME = 7
SAMPLES_PER_FRAME = 2048
MAX_TOKENS = 2520


generation = ContextVar("generation", default=None)


class HF:
    def __init__(self, model, device, executor):
        from inference import TTS

        self.tts = TTS(model, device=device)
        self.executor = executor
        self.metadata = {
            "lm_dtype": str(next(self.tts.lm.parameters()).dtype),
            "decoder_dtype": str(next(self.tts.vocos.parameters()).dtype),
            "decoder_device": device,
        }

    def generate(self, p):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="generation hit max_new_tokens.*")
            return self.tts(p.text, speaker=p.speaker, seed=p.seed)

    async def chunks(self, p):
        yield await asyncio.get_running_loop().run_in_executor(
            self.executor, self.generate, p
        )


class VLLM:
    """Decode real SNAC IDs with the pinned checkpoint's codec and vocoder."""

    def __init__(self, model, args, session, executor):
        from inference import SNAC_REPO, _load_vocos
        from snac import SNAC
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.base = self.tok.convert_tokens_to_ids("<|snac_0|>")
        self.stops = [
            self.tok.convert_tokens_to_ids("<|end_of_speech|>"),
            self.tok.eos_token_id,
        ]
        self.codec = SNAC.from_pretrained(SNAC_REPO).to(args.decoder_device).eval()
        self.decoder = _load_vocos(
            str(Path(model) / "vocos/best.pt"), args.decoder_device
        )
        self.args, self.session, self.executor = args, session, executor
        self.metadata = {
            "decoder_device": args.decoder_device,
            "decoder_dtype": str(next(self.decoder.parameters()).dtype),
            "base_url": args.base_url,
            "served_model": args.served_model,
            "flush_frames": args.flush_frames,
            "lookahead_frames": args.lookahead_frames,
        }

    def decode(self, ids):
        import torch
        from inference import ids_to_codes

        with torch.inference_mode():
            codes = ids_to_codes(ids, self.base, self.args.decoder_device)
            if codes[0].shape[-1] != len(ids) // TOKENS_PER_FRAME:
                raise ValueError("invalid codec frame")
            z = self.codec.quantizer.from_codes(codes)
            return self.decoder(z.float())[0, 0].clamp(-1, 1).float().cpu().numpy()

    async def chunks(self, p):
        import numpy as np
        from inference import build_prompt

        body = {
            "model": self.args.served_model,
            "prompt": build_prompt(self.tok, p.text, p.speaker),
            "max_tokens": MAX_TOKENS,
            "temperature": 0.6,
            "top_p": 0.9,
            "top_k": 50,
            "seed": p.seed,
            "add_special_tokens": False,
            "stop_token_ids": self.stops,
            "return_token_ids": True,
            "stream": True,
        }
        ids, emitted = [], []
        offset = frames_at_flush = 0
        finish = None
        done = False
        loop = asyncio.get_running_loop()
        async with self.session.post(
            self.args.base_url.rstrip("/") + "/completions", json=body
        ) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"HTTP {response.status}: {(await response.text())[:300]}"
                )
            async for line in response.content:
                if not line.startswith(b"data:"):
                    continue
                event = line[5:].strip()
                if event == b"[DONE]":
                    done = True
                    break
                obj = json.loads(event)
                if "error" in obj:
                    raise RuntimeError(str(obj["error"])[:300])
                for choice in obj.get("choices", []):
                    ids.extend(choice.get("token_ids") or [])
                    finish = choice.get("finish_reason") or finish
                    if (stats := generation.get()) is not None:
                        stats.update(output_tokens=len(ids), finish_reason=finish)
                frames = len(ids) // TOKENS_PER_FRAME
                if (
                    self.args.flush_frames
                    and frames - frames_at_flush
                    >= self.args.flush_frames
                    + (self.args.lookahead_frames if offset == 0 else 0)
                ):
                    wav = await loop.run_in_executor(
                        self.executor, self.decode, ids[: frames * TOKENS_PER_FRAME]
                    )
                    end = len(wav) - SAMPLES_PER_FRAME * self.args.lookahead_frames
                    if end > offset:
                        chunk = wav[offset:end].copy()
                        emitted.append(chunk)
                        offset, frames_at_flush = end, frames
                        yield chunk
        if not done or finish != "stop":
            raise ValueError(f"incomplete speech generation: {finish}")
        if ids and ids[-1] in self.stops:
            ids.pop()
        if len(ids) % TOKENS_PER_FRAME:
            raise ValueError("incomplete final codec frame")
        wav = await loop.run_in_executor(self.executor, self.decode, ids)
        if emitted and not np.allclose(
            np.concatenate(emitted), wav[:offset], atol=1 / 32768, rtol=0
        ):
            raise ValueError(
                "streamed samples differ from full decoding by more than one PCM16 step"
            )
        if len(wav) > offset:
            yield wav[offset:]


async def request(engine, prompt, path, buffer_s):
    import numpy as np
    import soundfile as sf

    start = time.perf_counter()
    chunks = []
    trace = []
    stats = {"output_tokens": None, "finish_reason": None}
    token = generation.set(stats)
    audio = 0.0
    first = None
    first_duration = 0.0
    try:
        async for chunk in engine.chunks(prompt):
            now = time.perf_counter() - start
            if chunk.ndim != 1 or not len(chunk) or not np.isfinite(chunk).all():
                raise ValueError("invalid waveform")
            if first is None:
                first = now
                first_duration = len(chunk) / SAMPLE_RATE
            trace.append((now, len(chunk)))
            chunks.append(chunk)
            audio += len(chunk) / SAMPLE_RATE
        elapsed = time.perf_counter() - start
        wav = np.concatenate(chunks)
        rms = float(np.sqrt(np.mean(wav**2)))
        if rms < 1e-5:
            raise ValueError("silent waveform")
        onset = speech_onset(wav, SAMPLE_RATE)
        buffers = {
            s: playback(trace, s, onset, SAMPLE_RATE)
            for s in {0.1, 0.25, 0.5, buffer_s}
        }
        sf.write(path, wav, SAMPLE_RATE)
        return {
            "first_audio_s": first,
            "leading_silence_s": onset / SAMPLE_RATE if onset is not None else None,
            "input_chars_per_s": len(prompt.text) / elapsed,
            "e2e_rtf": elapsed / audio,
            "e2e_s": elapsed,
            "audio_s": audio,
            "speed": audio / elapsed,
            "after_start_speed": (audio - first_duration) / (elapsed - first)
            if len(chunks) > 1
            else None,
            **stats,
            **buffers[buffer_s],
            "chunk_trace": trace,
            "playback_by_buffer_s": buffers,
            "chunks": len(chunks),
            "rms": rms,
            "wav": path.name,
        }
    except Exception as exc:  # noqa: BLE001 -- keep failed requests in the trial
        return {
            **stats,
            "chunk_trace": trace,
            "error": f"{type(exc).__name__}: {exc}",
            "e2e_s": time.perf_counter() - start,
        }
    finally:
        generation.reset(token)


def arrival_offsets(count, rate, pattern, seed):
    """Schedule against one monotonic origin so slow requests never reset the clock."""
    if rate is None:
        return [None] * count
    if pattern == "fixed":
        return [i / rate for i in range(count)]
    rng = random.Random(seed)
    elapsed = 0.0
    offsets = []
    for _ in range(count):
        elapsed += rng.expovariate(rate)
        offsets.append(elapsed)
    return offsets


async def measure_level(args, engine, prompts, users, sampler, margin):
    batch = prompts * args.repeats
    offsets = arrival_offsets(
        len(batch), args.arrival_rate, args.arrival_pattern, args.arrival_seed
    )
    jobs = iter(enumerate(batch))
    rows = []
    aborted = asyncio.Event()

    async def worker():
        for i, p in jobs:
            if aborted.is_set():
                break
            delay = 0.0
            if offsets[i] is not None:
                scheduled = start + offsets[i]
                remaining = scheduled - time.perf_counter()
                if remaining > 0:
                    try:
                        await asyncio.wait_for(aborted.wait(), timeout=remaining)
                        break
                    except TimeoutError:
                        pass
                delay = max(0, time.perf_counter() - scheduled)
            issued = time.time()
            row = await request(
                engine, p, args.out / f"u{users}-{i}.wav", args.buffer_s
            )
            if "error" in row and row.get("finish_reason") != "length":
                aborted.set()
            row["scheduled_offset_s"] = offsets[i]
            row["queue_s"] = delay
            row["scheduled_e2e_s"] = row["e2e_s"] + delay
            audible = row.get("audible_start_s")
            row["scheduled_audible_start_s"] = (
                audible + delay if audible is not None else None
            )
            row["usable"] = usable(row, args.audible_budget_s, args.stall_budget_s)
            row.update(index=i, users=users, t_start=issued, **vars(p))
            rows.append(row)
            with (args.out / "requests.jsonl").open("a") as f:
                print(json.dumps(row, ensure_ascii=False), file=f)

    wall_start, start = time.time(), time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(users)))
    wall = time.perf_counter() - start
    ok = [r for r in rows if "error" not in r]

    level = {
        "timed_start_unix": wall_start,
        "timed_end_unix": wall_start + wall,
        "users": users,
        "planned": len(prompts) * args.repeats,
        "issued": len(rows),
        "ok": len(ok),
        "wall_s": wall,
        "usable": sum(r["usable"] for r in rows),
        "usable_per_minute": 60 * sum(r["usable"] for r in rows) / wall,
        "completed_per_minute": 60 * len(ok) / wall,
        "scheduled_e2e_s": summarize(r["scheduled_e2e_s"] for r in rows),
        "scheduled_audible_start_s": summarize(
            r["scheduled_audible_start_s"]
            for r in ok
            if r["scheduled_audible_start_s"] is not None
        ),
        "audio_s_per_s": sum(r["audio_s"] for r in ok) / wall,
        "within_margin": sum(r["speed"] >= margin for r in ok),
        "service_target_met": sum(meets_speed(r, margin) and r["stall_s"] == 0 for r in ok),
        "live_passed": sum(r["usable"] and meets_speed(r, margin) for r in ok),
        "after_start_speed": summarize(
            r["after_start_speed"] for r in ok if r["after_start_speed"] is not None
        ),
        "streamed": sum(r["after_start_speed"] is not None for r in ok),
        "within_stream_margin": sum(
            r["after_start_speed"] is not None and r["after_start_speed"] >= margin
            for r in ok
        ),
        "stalled": sum(r["stall_s"] > 0 for r in ok),
        "gpu": sampler.window(wall_start, wall_start + wall) if sampler else None,
        **{
            k: summarize(r[k] for r in ok)
            for k in ("first_audio_s", "e2e_s", "speed", "chunks")
        },
    }
    return level


async def run(args):
    import aiohttp
    import torch

    model = resolve_model_dir(args.model_dir)
    sys.path.insert(0, model)
    prompts = workload(args.texts, args.manifest)
    if (
        not prompts
        or min(args.users) < 1
        or args.repeats < 1
        or max(args.users) > len(prompts) * args.repeats
    ):
        raise ValueError("each client needs at least one request")
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = args.out / "workload.jsonl"
    if args.manifest:
        manifest.write_bytes(Path(args.manifest).read_bytes())
    else:
        manifest.write_text(
            "".join(json.dumps(vars(p), ensure_ascii=False) + "\n" for p in prompts)
        )
    margin = load_yaml("spec.yaml")["slo"]["tts_realtime_margin"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=120)
        ) as session:
            engine = (
                HF(model, args.device, executor)
                if args.engine == "hf"
                else VLLM(model, args, session, executor)
            )
            run = run_record("live TTS", {"margin": margin, "audible_budget_s": args.audible_budget_s,
                                          "stall_budget_s": args.stall_budget_s},
                             {"users": args.users, "repeats": args.repeats})
            report = {
                "bench": "tts_waveform", "run": run, "run_id": run["id"], "input_origin": "text_manifest",
                "workload_sha256": file_sha256(manifest),
                "arrival_pattern": args.arrival_pattern
                if args.arrival_rate
                else "closed-loop",
                "arrival_seed": args.arrival_seed,
                "engine": args.engine,
                "model": model,
                "torch": str(torch.__version__),
                "margin": margin,
                "buffer_s": args.buffer_s,
                "sample_rate": SAMPLE_RATE,
                "gpu": args.gpu,
                "arrival_rate_per_s": args.arrival_rate,
                "audible_budget_s": args.audible_budget_s,
                "stall_budget_s": args.stall_budget_s,
                "onset_detector": "first 20 ms frame >= -40 dBFS RMS",
                "manifest": args.manifest,
                "repeats": args.repeats,
                **engine.metadata,
                "levels": [],
            }
            write_result(args.out / "summary.json", report, checkpoint=True)
            warmup = (
                prompts[0]
                if args.warmup_first
                else Prompt("en", "Amit", "We are ready to begin.", 999)
            )
            report["warmup_prompt"] = vars(warmup)
            warm = await request(engine, warmup, args.out / "warmup.wav", args.buffer_s)
            report["warmup"] = warm
            write_result(args.out / "summary.json", report, checkpoint=True)
            if "error" in warm:
                raise RuntimeError(f"warmup: {warm['error']}")
            sampler = (
                GpuSampler([args.gpu], physical_xpu_ids=True).start()
                if args.gpu is not None
                else None
            )
            try:
                for users in args.users:
                    level = await measure_level(
                        args, engine, prompts, users, sampler, margin
                    )
                    report["levels"].append(level)
                    write_result(args.out / "summary.json", report, checkpoint=True)
                    print(
                        f"clients={users} planned={level['planned']} issued={level['issued']} "
                        f"completed={level['ok']} usable={level['usable']} audio_s/s={level['audio_s_per_s']:.2f}",
                        flush=True,
                    )
                    if level["ok"] != level["issued"] or (
                        users >= 2 and level["service_target_met"] != level["ok"]
                    ):
                        break
            finally:
                if sampler:
                    sampler.stop()
                publish_traces(args.out / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("hf", "vllm"), required=True)
    p.add_argument("--model-dir", default="bodhan-ai/indic-speak")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--texts")
    inputs.add_argument("--manifest")
    p.add_argument("--arrival-rate", type=float, help="scheduled requests per second")
    p.add_argument("--arrival-pattern", choices=["fixed", "poisson"], default="fixed")
    p.add_argument("--arrival-seed", type=int, default=1004)
    p.add_argument("--audible-budget-s", type=float, default=1.5)
    p.add_argument("--stall-budget-s", type=float, default=0)
    p.add_argument(
        "--warmup-first",
        action="store_true",
        help="reproduce the historical first-prompt warmup",
    )
    p.add_argument("--device", default="xpu")
    p.add_argument("--decoder-device", default="cpu")
    p.add_argument("--base-url", default="http://127.0.0.1:8004/v1")
    p.add_argument("--served-model", default="indic-speak")
    p.add_argument("--users", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--flush-frames", type=int, default=0)
    p.add_argument("--lookahead-frames", type=int, default=8)
    p.add_argument("--buffer-s", type=float, default=0.25)
    p.add_argument("--gpu", type=int, help="physical accelerator index for telemetry")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if min(args.flush_frames, args.lookahead_frames, args.buffer_s) < 0:
        p.error("window sizes must be nonnegative")
    if min(args.audible_budget_s, args.stall_budget_s) < 0 or (
        args.arrival_rate is not None and args.arrival_rate <= 0
    ):
        p.error("invalid latency budget or arrival rate")
    if args.arrival_pattern == "poisson" and args.arrival_rate is None:
        p.error("Poisson arrivals require --arrival-rate")
    if args.arrival_rate is not None and not math.isfinite(args.arrival_rate):
        p.error("arrival rate must be finite")
    asyncio.run(run(args))
