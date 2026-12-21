"""Measure a warm ASR worker through its HTTP upload endpoint on loopback."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import random
import tempfile
import time
import wave
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import aiohttp
from aiohttp import web
from workloads.asr.scoring import served_pass
from workloads.asr.batch import SpeechBatcher
from asr_bench import Backend, norm_words
from common import (
    GpuSampler,
    edit_distance,
    file_sha256,
    load_yaml,
    resolve_model_dir,
    run_record,
    summarize,
    write_result,
)

MAX_AUDIO_S = 30
MAX_UPLOAD_BYTES = 2 << 20
CLOCK = time.perf_counter


@dataclass(frozen=True)
class Clip:
    path: Path
    language: str
    reference: str
    seconds: float
    digest: str


def load_clips(manifest):
    clips = []
    skipped = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        name, language, reference = line.split("\t", 2)
        path = manifest.parent / name
        with wave.open(str(path)) as audio:
            seconds = audio.getnframes() / audio.getframerate()
            supported = (
                audio.getnchannels(),
                audio.getframerate(),
                audio.getsampwidth(),
            ) == (1, 16000, 2)
        if not supported or not 0 < seconds <= MAX_AUDIO_S or not norm_words(reference):
            skipped += 1
            continue
        clips.append(
            Clip(
                path,
                language,
                reference,
                seconds,
                file_sha256(path),
            )
        )
    if not clips:
        raise ValueError(
            "manifest needs labeled mono 16 kHz PCM16 WAV files up to 30 s"
        )
    return clips, skipped


class SpeechService:
    def __init__(self, backend, executor, capacity, batcher=None):
        self.batcher = batcher
        self.backend = backend
        self.executor = executor
        self.capacity = capacity
        self.pending = 0

    def infer(self, data, language, queued):
        started = CLOCK()
        with tempfile.NamedTemporaryFile(suffix=".wav") as upload:
            upload.write(data)
            upload.flush()
            (transcript,) = self.backend.transcribe([upload.name], language, 1)
        return {
            "text": transcript,
            "queue_s": started - queued,
            "service_s": CLOCK() - started,
        }

    async def transcribe(self, request):
        if self.pending >= self.capacity:
            raise web.HTTPTooManyRequests()
        self.pending += 1
        try:
            data = await request.read()
            language = request.query["language"]
            with wave.open(io.BytesIO(data)) as audio:
                if not 0 < audio.getnframes() <= MAX_AUDIO_S * audio.getframerate():
                    raise web.HTTPBadRequest(text="invalid clip duration")
            queued = CLOCK()
            if self.batcher:
                result = await self.batcher.transcribe(data, language, queued)
            else:
                result = await asyncio.get_running_loop().run_in_executor(
                    self.executor, self.infer, data, language, queued
                )
            return web.json_response({**result, "id": request.query["id"]})
        except (KeyError, wave.Error, EOFError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        finally:
            self.pending -= 1


async def submit(client, url, clip, data, request_id):
    row = {
        "id": request_id,
        "clip": clip.digest,
        "language": clip.language,
        "audio_s": clip.seconds,
    }
    started = CLOCK()
    try:
        async with client.post(
            url, data=data, params={"id": request_id, "language": clip.language}
        ) as response:
            response.raise_for_status()
            body = await response.json()
            if body["id"] != request_id or not isinstance(body["text"], str):
                raise ValueError("invalid ASR response")
            row.update(
                text=body["text"],
                batch_size=body.get("batch_size", 1),
                service_s=body["service_s"],
                queue_s=body["queue_s"],
            )
    except (TimeoutError, aiohttp.ClientError, ValueError, KeyError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["e2e_s"] = CLOCK() - started
    return row


def quality(rows, clips):
    counts = defaultdict(Counter)
    for row in rows:
        ref = norm_words(clips[row["input_index"]].reference)
        hyp = norm_words(row["text"])
        chars = "".join(ref)
        counts[row["language"]].update(
            words=len(ref),
            word_errors=edit_distance(ref, hyp),
            chars=len(chars),
            char_errors=edit_distance(chars, "".join(hyp)),
        )
    return {
        lang: {
            **c,
            "wer": c["word_errors"] / c["words"],
            "cer": c["char_errors"] / c["chars"],
        }
        for lang, c in counts.items()
    }


async def measure(client, url, cohort, users, limit, out):
    # Read the corpus before timing to isolate upload, queue, and inference costs.
    payloads = {clip.path: clip.path.read_bytes() for clip in cohort}
    work = iter(enumerate(cohort))
    rows = []

    async def user():
        for i, clip in work:
            row = await submit(client, url, clip, payloads[clip.path], f"{users}-{i}")
            row["input_index"] = i
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

    started_unix = time.time()
    started = CLOCK()
    await asyncio.gather(*(user() for _ in range(users)))
    wall = CLOCK() - started
    ok = [row for row in rows if "error" not in row]
    timings = {
        key: summarize(row[key] for row in ok)
        for key in ("e2e_s", "queue_s", "service_s")
    }
    level = {
        "users": users,
        "sent": len(rows),
        "completed": len(ok),
        "wall_s": wall,
        "timed_start_unix": started_unix,
        "timed_end_unix": started_unix + wall,
        **timings,
        "audio_s_per_s": sum(row["audio_s"] for row in ok) / wall,
        "on_time_audio_s_per_s": sum(r["audio_s"] for r in ok if r["e2e_s"] <= limit)
        / wall,
        "quality": quality(ok, cohort),
        "requests_by_batch_size": dict(Counter(row["batch_size"] for row in ok)),
    }
    level["latency_pass"] = served_pass(level, limit)
    return level


async def sweep(args, service, cohort, golden, report, sampler):
    app = web.Application(client_max_size=MAX_UPLOAD_BYTES)
    app.router.add_post("/transcribe", service.transcribe)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/transcribe"
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=args.timeout)
        ) as client:
            clip = cohort[0]
            warm = await submit(client, url, clip, clip.path.read_bytes(), "golden")
            if warm.get("text") != golden or not golden.strip():
                raise RuntimeError(
                    f"served golden transcript failed direct comparison: {warm.get('error', 'mismatch')}"
                )
            report["golden_match"] = True
            with (args.out / "requests.jsonl").open("x") as out:
                for users in args.users:
                    start = time.time()
                    level = await measure(
                        client, url, cohort, users, report["limit_s"], out
                    )
                    if sampler:
                        level["gpu"] = sampler.window(start, time.time())
                    report["levels"].append(level)
                    print(
                        f"users={users} p95={level['e2e_s'].get('p95')} pass={level['latency_pass']}",
                        flush=True,
                    )
                    write_result(args.out / "summary.json", report)
                    if not level["latency_pass"]:
                        break
    finally:
        await runner.cleanup()


def parse_args(argv=None):
    config = load_yaml("served_asr.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new run directory")
    parser.add_argument("--device", required=True, choices=("cuda", "xpu", "cpu"))
    parser.add_argument("--backend", choices=("hf", "nemo"), default=config["backend"])
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="auto",
        help="HF model parameter dtype; auto uses the checkpoint loader default",
    )
    parser.add_argument("--model-dir", default=config["model"])
    parser.add_argument("--users", nargs="+", type=int, default=config["users"])
    parser.add_argument(
        "--gpu", type=int, help="physical GPU index for device telemetry"
    )
    parser.add_argument("--requests", type=int, default=config["requests"])
    parser.add_argument("--seed", type=int, default=config["seed"])
    parser.add_argument("--timeout", type=float, default=config["timeout_s"])
    parser.add_argument(
        "--batch-size",
        type=int,
        choices=(1, 2, 4, 8, 10, 12, 14, 16, 20, 24, 32),
        default=config["batch_size"],
    )
    parser.add_argument("--batch-wait-ms", type=float, default=config["batch_wait_ms"])
    args = parser.parse_args(argv)
    if args.backend != "hf" and args.dtype != "auto":
        parser.error("--dtype requires the HF backend")
    if args.batch_wait_ms < 0 or (args.batch_size > 1 and args.backend != "hf"):
        parser.error("batched decoding requires the HF backend and a nonnegative wait")
    if min(args.users) < 1 or args.requests < max(args.users) or args.timeout <= 0:
        parser.error(
            "need positive concurrency and timeout, and at least one request per user"
        )
    return args


def main():
    args = parse_args()
    clips, skipped = load_clips(args.manifest)
    random.Random(args.seed).shuffle(clips)
    cohort = [clips[i % len(clips)] for i in range(args.requests)]
    args.out.mkdir(parents=True, exist_ok=False)
    import torch

    model = resolve_model_dir(args.model_dir)
    dtype = None if args.dtype == "auto" else getattr(torch, args.dtype)
    backend = Backend(args.backend, model, args.device, dtype=dtype)
    module = backend.model.model if args.backend == "hf" else backend.model
    parameter = next(module.parameters())
    parameter_dtypes = sorted(
        {str(p.dtype) for p in module.parameters() if p.is_floating_point()}
    )
    if dtype is not None and str(dtype) not in parameter_dtypes:
        raise RuntimeError(f"requested {dtype}, loaded {parameter_dtypes}")
    if parameter.device.type != args.device:
        raise RuntimeError(
            f"model loaded on {parameter.device}, requested {args.device}"
        )
    (golden,) = backend.transcribe([str(cohort[0].path)], cohort[0].language, 1)
    limit = load_yaml("spec.yaml")["slo"]["asr_latency_p95_s"]
    report = {
        "bench": "served_asr", "input_origin": "synthetic" if "tts_wavs" in str(args.manifest) else "manifest",
        "run": run_record("served ASR", {"p95_s": limit}, {"requests": args.requests}),
        "limit_s": limit,
        "model": model,
        "backend": args.backend,
        "device": args.device,
        "device_mask": os.getenv("ZE_AFFINITY_MASK")
        or os.getenv("CUDA_VISIBLE_DEVICES"),
        "parameter_device": str(parameter.device),
        "requested_dtype": args.dtype,
        "floating_parameter_dtypes": parameter_dtypes,
        "parameter_dtype": str(parameter.dtype),
        "torch": str(torch.__version__),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "batch_wait_ms": args.batch_wait_ms if args.batch_size > 1 else 0,
        "users": args.users,
        "manifest_sha256": file_sha256(args.manifest),
        "eligible_clips": len(clips),
        "excluded_clips": skipped,
        "distinct_tested": len({c.digest for c in cohort}),
        "levels": [],
    }
    sampler = (
        GpuSampler([args.gpu], physical_xpu_ids=True).start()
        if args.gpu is not None
        else None
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            batcher = (
                SpeechBatcher(backend, executor, args.batch_wait_ms, args.batch_size)
                if args.batch_size > 1
                else None
            )
            service = SpeechService(backend, executor, max(args.users), batcher)
            asyncio.run(sweep(args, service, cohort, golden, report, sampler))
    finally:
        if sampler:
            sampler.stop()


if __name__ == "__main__":
    main()
