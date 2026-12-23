"""Map recorded calls to redacted ATIF v2 steps. Never expand aggregate counts."""

import json
import math
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from atif import v2

from bench.evidence.records import digest

from .writer import write

NS = "com.proximal.benchmark"
LLM = {"llm_sessions", "tutor_judge", "standard", "full-context"}
OUTCOMES = {
    "completed": "completed",
    "timeout": "timed_out",
    "cancelled": "cancelled",
    "failed": "errored",
    "interrupted": "cancelled",
}
FIELDS = (
    "attempt",
    "tpot_ms",
    "max_chunk_gap_s",
    "compacted",
    "queue_s",
    "service_s",
    "audio_s",
    "batch_size",
    "wer",
    "cer",
    "e2e_rtf",
    "rtf",
    "first_audio_s",
    "stall_s",
    "audible_start_s",
    "usable",
    "chars",
    "blocks",
    "layout_s",
    "recognition_s",
    "region_cer",
    "tokens",
    "first_4_frames_s",
    "hit_max_tokens",
    "score",
    "passed",
    "word_errors",
    "words",
    "char_errors",
    "word_edits",
    "char_edits",
)
LOAD = ("concurrency", "users", "workers", "context", "kv_cache_usage_max", "preemptions")


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def numeric(row, keys):
    return {k: row[k] for k in keys if isinstance(row.get(k), bool) or number(row.get(k))}


def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")


def usage_fields(usage):
    return dict(
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
    )


def step(row, base, model, recorded):
    info = {**base, **numeric(row, FIELDS)}
    duration = next((row[k] for k in ("e2e_s", "latency_s", "wall_s") if number(row.get(k))), None)
    start = row.get("t_start")
    if number(start) and number(row.get("t_end")) and row["t_end"] >= start:
        duration = row["t_end"] - start
    if number(start):
        recorded = stamp(start)
    else:
        info["timestamp_basis"] = "export"
    end = stamp(start + duration) if number(start) and duration is not None else None
    quality = row.get("quality") or {}
    if quality.get("reference_chars") and number(quality.get("character_edits")):
        info["region_cer"] = quality["character_edits"] / quality["reference_chars"]
    success = row.get("ok", "error" not in row)
    outcome = row.get("outcome", "completed" if success else "failed")
    reason = OUTCOMES[outcome]
    info["outcome"] = reason
    attrs = {}
    if base["workload"] in LLM:
        usage = {**usage_fields(row.get("usage") or {}), **row}
        metrics = {}
        for src, dest in (
            ("prompt_tokens", "input_tokens"),
            ("completion_tokens", "output_tokens"),
            ("cached_tokens", "cache_read_tokens"),
            ("reasoning_tokens", "reasoning_tokens"),
        ):
            if type(usage.get(src)) is int and usage[src] >= 0:
                metrics[dest] = usage[src]
        if duration is not None:
            metrics["duration_ms"] = duration * 1000
        if number(row.get("ttft_s")):
            metrics["time_to_first_token_ms"] = row["ttft_s"] * 1000
        if number(row.get("cost_usd")) and row.get("cost_source") in ("reported", "estimated"):
            metrics.update(cost_usd=row["cost_usd"], cost_source=row["cost_source"])
        if row.get("role") in ("tutor", "judge", "retrieval"):
            info["role"] = row["role"]
        if row.get("retry_of"):
            info["retry_of"] = digest(row["retry_of"])
        if row.get("request_id"):
            info["request_id"] = digest(row["request_id"])
        attrs.update(source="agent", stop_reason=reason, metrics=v2.StepMetrics(**metrics))
        if model:
            # Paths and URLs can include user names and credentials.
            public = re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?", model)
            attrs["model"] = v2.ModelMetadata(name=model if public else "model-" + digest(model)[:16])
    else:
        # The SDK counts any StepMetrics as an LLM invocation.
        attrs["source"] = "system"
        if duration is not None:
            info["duration_ms"] = duration * 1000
        if number(row.get("ttft_s")):
            info["time_to_first_token_ms"] = row["ttft_s"] * 1000
    return recorded, v2.StepEvent(
        **attrs,
        start_time=recorded if number(start) else None,
        end_time=end,
        extensions={NS: info},
        content=[v2.ContentPartEvent(text="[redacted]")],
    )


def events(identity, rows, base, models, recorded):
    for i, row in enumerate(rows):
        model = models.get(row.get("role"), models[None])
        timestamp, item = step(row, base, model, recorded)
        if i == 0:
            yield v2.TrajectoryEvent(
                event_id=identity + "-start",
                timestamp=timestamp,
                trajectory=v2.TrajectoryPatch(agent=v2.AgentMetadataPatch(name="proximal")),
            )
        key = f"{identity}-{i}"
        yield v2.TrajectoryEvent(event_id=key, timestamp=timestamp, response_id=key, step=item)
    status = {"completed": "completed", "cancelled": "cancelled"}.get(
        item.extensions[NS]["outcome"], "failed"
    )
    yield v2.TrajectoryEvent(
        event_id=identity + "-end",
        timestamp=item.end_time or timestamp,
        trajectory=v2.TrajectoryPatch(status=status),
    )


def public_requests(raw):
    """vLLM can omit details or omit failures from its arrays."""
    fields = ("ttfts", "latencies", "output_lens")
    if not all(isinstance(raw.get(k), list) for k in fields):
        return
    n = len(raw["ttfts"])
    errors = raw.get("errors") or []
    if any(len(raw[k]) != n for k in fields) or (errors and len(errors) != n):
        return
    if n - sum(bool(e) for e in errors) != raw.get("completed"):
        return
    inputs = raw.get("input_lens") or []
    for i, (first, duration, tokens) in enumerate(zip(*(raw[k] for k in fields))):
        row = dict(ok=not errors or not errors[i], ttft_s=first, e2e_s=duration, completion_tokens=tokens)
        if len(inputs) == n:
            row["prompt_tokens"] = inputs[i]
        if number(tokens) and tokens > 1 and number(duration) and number(first) and duration >= first:
            row["tpot_ms"] = 1000 * (duration - first) / (tokens - 1)
        yield row


def context_requests(folder):
    for row in json.loads((folder / "requests.json").read_text()):
        if row["state"] == "unissued":
            continue
        start = row["issued_at_monotonic_s"]
        item = dict(
            t_start=row.get("t_start"),
            usage=row["usage"],
            outcome=row["state"],
            e2e_s=row["finished_at_s"] - start,
        )
        if row["first_output_s"] is not None:
            item["ttft_s"] = row["first_output_s"] - start
            tokens = (row["usage"] or {}).get("completion_tokens")
            if tokens and tokens > 1 and row.get("last_output_s") is not None:
                item["tpot_ms"] = 1000 * (row["last_output_s"] - row["first_output_s"]) / (tokens - 1)
        yield item
    retrieval = folder / "retrieval.json"
    if retrieval.is_file():
        for row in json.loads(retrieval.read_text()):
            yield dict(
                role="retrieval",
                passed=row["passed"],
                usage=row.get("usage"),
                t_start=row.get("t_start"),
                t_end=row.get("t_end"),
            )


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def loads(path, data):
    workload = data["bench"]
    levels = data.get("levels", [])
    root = path.parent
    if workload in {"tts_waveform", "served_asr"}:
        log = lines(root / "requests.jsonl")
        for level in levels:
            count = level["sent" if workload == "served_asr" else "issued"]
            rows = list(islice(log, count))
            if len(rows) != count:
                raise ValueError("Incomplete media request log")
            yield level, rows
    elif workload in {"standard", "full-context", "ocr"}:
        artifacts = root / Path(data["artifacts"]).name
        for level in levels:
            if workload == "standard":
                raw = artifacts / f"c{level['concurrency']}" / "raw.json"
                yield level, public_requests(json.loads(raw.read_text()))
            elif workload == "full-context":
                yield level, context_requests(artifacts / f"ctx{level['context']}-c{level['concurrency']}")
            else:
                yield level, lines(artifacts / f"workers-{level['workers']}" / "requests.jsonl")
    elif workload in {"bodhan_asr", "bodhan_ocr"}:
        yield {}, lines(root / "items.jsonl")
    elif workload == "tts" and data.get("mode") == "hf":
        yield {}, data["rows"]
    elif workload in {"tutor_judge", "asr", "tts_intelligibility"}:
        yield {}, data.get("requests", [])
        # Offline ASR measures batch throughput across many inputs with one clock.
        for level in data.get("throughput", []):
            yield level, ()
    elif workload in {"tts", "llm_sessions"}:
        for level in levels:
            yield level, level.get("requests", [])
    else:
        raise ValueError("Unsupported benchmark result")


def conversations(workload, rows):
    if workload in {"llm_sessions", "tutor_judge"}:
        sessions = defaultdict(list)
        for row in rows:
            sessions[row["session"], row.get("episode")].append(row)
        yield from sessions.values()
    else:
        for row in rows:
            yield [row]


def export_result(path, data, output):
    workload = data["bench"]
    trial = digest(data["run"]["id"])[:24]
    target = data.get("target") if isinstance(data.get("target"), dict) else {}
    models = {
        None: data.get("target_name") or target.get("model"),
        "tutor": data.get("tutor_model"),
        "judge": data.get("judge_model"),
    }
    recorded = stamp(time.time())
    unavailable = []

    def groups():
        for index, (level, rows) in enumerate(loads(Path(path), data)):
            base = dict(workload=workload, load_index=index, trial=trial, **numeric(level, LOAD))
            if workload == "served_asr":
                languages = (level.get("quality") or {}).values()
                words = sum(item.get("words", 0) for item in languages)
                if words:
                    base["load_wer"] = sum(item["word_errors"] for item in languages) / words
            if data.get("run", {}).get("input_origin") == "demo":
                base["demo"] = True
            if number(target.get("gpus")):
                base["gpus"] = target["gpus"]
            count = 0
            for count, calls in enumerate(conversations(workload, rows), 1):
                identity = f"{trial}-{index}-{count}"
                yield identity, events(identity, calls, base, models, recorded)
            if not count:
                unavailable.append(index)

    return write(output, groups(), unavailable=unavailable, judge_cost=data.get("judge_cost_usd"))
