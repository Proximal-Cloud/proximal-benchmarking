"""Project terminal local evidence into a compact, typed dashboard record."""

import os
import re
import uuid
from datetime import datetime
from pathlib import Path

from bench.core.config import load_yaml
from bench.evidence.records import revision

from .contract import (
    MACHINES,
    atomic,
    digest,
    encode,
    enqueue,
    identifier,
    read_json,
    utc,
    validate,
)

KINDS = {
    "asr": "asr",
    "served_asr": "asr",
    "tts": "tts",
    "tts_waveform": "tts",
    "ocr": "ocr",
    "llm_sessions": "socratic",
    "standard": "short",
}
MEDIA = {"asr": "Indic-Transcribe-Core", "tts": "Indic-Speak", "ocr": "IndicOCR"}
DATA = {
    "asr": "Recorded audio",
    "tts": "Tutoring prompts",
    "ocr": "Page images",
    "socratic": "Socratic",
    "short": "ShareGPT",
}


def source(path):
    if path.is_symlink():
        raise ValueError("symbolic link in run")
    return read_json(path.read_bytes()) if path.is_file() else {}


def first(*values):
    return next((v for v in values if v is not None), None)


def hexid(value):
    return (
        value
        if isinstance(value, str) and re.fullmatch("[a-f0-9]{7,64}", value)
        else None
    )


def model(domain, name):
    if domain in MEDIA:
        return MEDIA[domain]
    name = str(name).lower()
    for key, title in [
        ("31b", "Gemma 4 31B"),
        ("26b", "Gemma 4 26B"),
        ("qwen3-4b", "Qwen3 4B"),
    ]:
        if key in name:
            return title
    return "Unknown"


def project(row, measurement, kind, gpus):
    def number(k):
        v = row.get(k)
        return v if type(v) in (float, int) else None

    def percentile(*keys, p="p95"):
        for key in keys:
            stat = row.get(key)
            if isinstance(stat, dict) and stat.get(p) is not None:
                return stat[p] / (1000 if key.endswith("_ms") else 1)

    axis, load = next(
        (
            (label, row[k])
            for k, label in [
                ("batch_size", "batch"),
                ("workers", "workers"),
                ("users", "clients"),
                ("concurrency", "students" if kind == "llm_sessions" else "clients"),
            ]
            if k in row
        ),
        ("unknown", None),
    )
    if kind == "tts_hf":
        axis, load = "streams", 1
    rate = first(
        number("audio_s_per_s"),
        number("rtfx"),
        number("rtfx_single_stream"),
        number("pages_per_s"),
        number("output_tok_per_s"),
        number("output_throughput"),
    )
    timing = ("scheduled_e2e_s", "e2e_s", "e2el_ms", "latency_s", "latency_batch1_s")
    issued = first(
        measurement.get("issued"),
        number("issued"),
        number("sent"),
        number("num_prompts"),
        number("items"),
    )
    completed = first(
        measurement.get("completed"),
        number("completed"),
        number("ok"),
        number("pages"),
        number("items"),
    )
    failed = first(number("failed"), number("errors"))
    if (
        failed is None
        and issued is not None
        and completed is not None
        and kind == "served_asr"
    ):
        failed = issued - completed
    q = row.get("quality") or {}
    metrics = {
        "cer": q.get("region_cer"),
        "matched": q.get("matched_regions"),
        "regions": q.get("reference_regions"),
    }
    if kind == "served_asr":
        for k, errors, units in [
            ("wer", "word_errors", "words"),
            ("cer", "char_errors", "chars"),
        ]:
            count = sum(lang[units] for lang in q.values())
            if count:
                metrics[k] = sum(lang[errors] for lang in q.values()) / count
    if kind == "tts_waveform":
        metrics["first"] = percentile("first_audio_s")
        metrics["playback"] = percentile("speed", p="p50")
    if kind in ("llm_sessions", "standard"):
        metrics.update(
            first=percentile("ttft_s", "ttft_ms"),
            tpot=(row.get("tpot_ms") or {}).get("p95"),
            cache=first(
                number("cache_hit_rate_usage"), number("cache_hit_rate_metrics")
            ),
        )
    return dict(
        load=load,
        axis=axis,
        seconds=first(
            measurement.get("duration_s"),
            number("duration_s"),
            number("wall_s"),
            number("wall_s_total"),
            number("window_s"),
        ),
        gpus=gpus,
        rate=rate,
        issued=issued,
        completed=completed,
        failed=failed,
        planned=first(
            measurement.get("planned"), number("planned"), number("num_prompts")
        ),
        p95=percentile(*timing),
        p99=percentile(*timing, p="p99"),
        **{k: v for k, v in metrics.items() if v is not None},
    )


def native_trial(data, repeat, selected, allocated):
    kind = data["bench"]
    domain = KINDS[kind]
    run = data.get("run") or {}
    if kind == "tts":
        kind = (
            "tts_hf"
            if data.get("mode") == "hf" or "rtfx_single_stream" in data
            else "tts_tokens"
        )
    gpus = (data.get("target") or {}).get("gpus") if domain not in MEDIA else allocated
    levels = (
        [data]
        if kind == "tts_hf"
        else data.get("levels") or data.get("throughput") or []
    )
    measurements = data.get("measurements", [])
    loads = []
    if kind == "asr" and data.get("latency_batch1_s"):
        lat = project(
            {"latency_batch1_s": data["latency_batch1_s"]},
            measurements[0] if measurements else {},
            kind,
            gpus,
        )
        loads.append(lat | {"axis": "latency", "load": 1})
        measurements = measurements[1:]
        if selected is not None:
            selected += 1
    for i, row in enumerate(levels):
        m = row.get("measurement") or (measurements[i] if i < len(measurements) else {})
        loads.append(project(row, m, kind, gpus))
    name = data.get("target_name")
    dataset = DATA[domain]
    if kind == "standard" and data.get("dataset") != "sharegpt":
        dataset = "Other"
    trial = {
        "id": identifier(str(run.get("id") or f"{repeat}:{digest(encode(data))}")),
        "domain": domain,
        "mode": kind,
        "model": model(domain, name),
        "dataset": dataset,
        "repeat": repeat,
        "selected": selected,
        "loads": loads,
    }
    if kind == "asr":
        trial.update(wer=data.get("wer"), cer=data.get("cer"))
    if hexid(run.get("model_revision")):
        trial["model_revision"] = run["model_revision"]
    return trial


def begin(folder, machine, domains):
    if (folder / "publication.json").exists():
        raise ValueError("run identity already assigned")
    spec = load_yaml("spec.yaml")["machines"].get(machine, {})
    display = spec.get("display", {})
    info = {
        "id": str(uuid.uuid4()),
        "hardware": {
            k: display[k]
            for k in ("gpu_type", "gpu_count", "memory_gb")
            if k in display
        },
        "revision": revision(),
        "price": spec.get("usd_per_gpu_hour"),
        "started": utc(),
        "machine": machine,
        "requested": sorted(set(domains)),
        "state": "running",
    }
    atomic(folder / "publication.json", encode(info))


def queue_root():
    return Path(
        os.environ.get("BENCH_OUTBOX", Path.home() / ".bench-publish" / "ready")
    ).expanduser()


def finish(folder, state):
    info = source(folder / "publication.json")
    if not info:
        raise ValueError("missing original run identity")
    if info.get("state") not in ("running", state):
        raise ValueError("terminal state already recorded")
    info["state"] = state
    atomic(folder / "publication.json", encode(info))
    doc = export_run(folder)
    if doc["origin"] == "demo":
        return None
    return enqueue(queue_root(), doc)


def attempts(folder, run):
    """Retain execution attempts separately from billable measurement windows."""
    records = []

    def record(label, state, elapsed):
        step = re.fullmatch(r"(?:rep(\d+)/)?(.+)", label)
        if not step:
            return
        key = step[2].split(":")[0]
        for prefix, domain in (
            ("asr", "asr"),
            ("tts", "tts"),
            ("ocr", "ocr"),
            ("socratic", "socratic"),
            ("chatbot_sharegpt", "short"),
            ("public", "short"),
        ):
            if key == prefix or key.startswith(prefix + "_"):
                records.append(
                    {
                        "domain": domain,
                        "repeat": int(step[1] or 1),
                        "state": state
                        if state in ("done", "failed", "cancelled", "skipped")
                        else "interrupted",
                        "wall_seconds": elapsed
                        if elapsed is not None and elapsed >= 0
                        else None,
                    }
                )
                break

    for step in run.get("steps", []):
        elapsed = None
        if step.get("started") and step.get("ended"):
            elapsed = (
                datetime.fromisoformat(step["ended"])
                - datetime.fromisoformat(step["started"])
            ).total_seconds()
        record(step.get("key") or "", step.get("state"), elapsed)
    trail = folder / "trials.tsv"
    if trail.is_symlink():
        raise ValueError("unsafe trial journal")
    if trail.is_file():
        starts = {}
        for event in trail.read_text().splitlines():
            fields = event.split("\t")
            if len(fields) != 4:
                continue
            name, stamp, action, code = fields
            if action == "started":
                if name in starts:
                    record(name, "interrupted", None)
                starts[name] = int(stamp)
            elif action == "finished" and name in starts:
                record(
                    name,
                    "done" if code == "0" else "failed",
                    int(stamp) - starts.pop(name),
                )
        for name in starts:
            record(name, "interrupted", None)
    return records


def export_run(folder, machine=None, legacy_key=None, media_gpus=None):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("expected a run directory")
    info = source(folder / "publication.json")
    run = source(folder / "run.json")
    plan = run.get("plan", {})
    report = source(folder / "report.json")
    price = report.get("pricing") or {}
    if info.get("state") == "running" or (
        run.get("state") == "running"
        and info.get("state") not in ("failed", "cancelled")
    ):
        raise ValueError("run is still active")
    if not info and not legacy_key:
        raise ValueError(
            "standalone or historical runs require --legacy-key after verifying completion"
        )
    machine = (
        machine or info.get("machine") or plan.get("machine") or price.get("machine")
    )
    if machine not in MACHINES:
        raise ValueError("explicit machine required")
    if any(
        key and key != machine
        for key in (info.get("machine"), price.get("machine"), plan.get("machine"))
    ):
        raise ValueError("machine mismatch, review recorded pricing")
    if str(price.get("why_machine", "")).startswith("default_machine"):
        raise ValueError("default machine price requires review")
    repeats = source(folder / "repeats.json")
    n = plan.get("repeats", 1)
    dirs = [folder] if n == 1 else [folder / f"rep{i}" for i in range(1, n + 1)]
    reported = int(repeats["reported"][3:]) if repeats else (1 if n == 1 else None)
    demo = plan.get("engine") == "demo"
    trials = []
    starts = []
    for i, d in enumerate(dirs, 1):
        if d.is_symlink():
            raise ValueError("unsafe repeat")
        selections = source(d / "report.json").get("selected_loads", {})
        grades = {}
        for path in sorted(d.glob("*.json")):
            if path.name in (
                "run.json",
                "report.json",
                "repeats.json",
                "publication.json",
            ):
                continue
            data = source(path)
            if not isinstance(data, dict):
                continue
            kind = data.get("bench")
            if kind == "tutor_judge":
                grades[model("socratic", data.get("target_name"))] = data.get("score")
            if kind not in KINDS:
                continue
            record = data.get("run") or {}
            origins = (data.get("input_origin"), record.get("input_origin"))
            demo = (
                demo
                or bool(data.get("demo_fixture"))
                or any(o in ("demo", "placeholder", "synthetic") for o in origins)
            )
            if record.get("started_at"):
                starts.append(record["started_at"])
            allocated = 1 if info and kind in ("asr", "tts", "ocr") else media_gpus
            trial = native_trial(data, i, selections.get(path.name), allocated)
            for protocol_key, sha in (report.get("protocols") or {}).items():
                if (
                    protocol_key
                    == "|".join(
                        str(data.get(k, ""))
                        for k in ("bench", "target_name", "mode", "dataset")
                    )
                    and hexid(sha)
                    and len(sha) == 64
                ):
                    trial["protocol"] = sha
            trials.append(trial)
        quality = d / "tts_intelligibility"
        if quality.is_symlink():
            raise ValueError("unsafe scoring directory")
        groups = source(quality / "quality.json").get("groups", [])
        for t in trials:
            if t["repeat"] != i:
                continue
            if t["domain"] == "socratic" and t["model"] in grades:
                t["score"] = grades[t["model"]]
            if t["mode"] == "tts_hf" and groups:
                for metric, key, denom in (
                    ("wer", "word_edits", "words"),
                    ("cer", "char_edits", "chars"),
                ):
                    total = sum(g.get(denom, 0) for g in groups)
                    if total:
                        t[metric] = sum(g[key] for g in groups) / total
    if not trials and not info:
        raise ValueError("no supported trials")
    domains = sorted({t["domain"] for t in trials if t["loads"]})
    requested = info.get("requested") or domains
    state = info.get("state", run.get("state"))
    status = "done" if state == "done" else "unknown" if not state else "partial"
    if (
        set(requested) - set(domains)
        or not domains
        or any(not t["loads"] for t in trials)
    ):
        status = "partial"
    usd = price.get("usd_per_gpu_hour", info.get("price"))
    if usd == 0 and "placeholder" in (price.get("label") or "").lower():
        usd = None
    doc = {
        "schema": 1,
        "id": info.get("id") or identifier(f"{machine}:{legacy_key}"),
        "machine": machine,
        "started": info.get("started") or (utc(min(starts)) if starts else None),
        "origin": "demo" if demo else "native" if info else "legacy",
        "status": status,
        "price": usd,
        "price_status": "unknown"
        if usd is None
        else "placeholder"
        if machine == "ryzen"
        else "recorded",
        "revision": hexid(
            info.get("revision") or run.get("setup", {}).get("code_version")
        ),
        "requested": requested,
        "reported": reported,
        "trials": trials,
    }
    if info.get("hardware"):
        doc["hardware"] = info["hardware"]
    if info and (windows := attempts(folder, run)):
        doc["attempts"] = windows
        if any(w["state"] != "done" for w in windows):
            doc["status"] = status = "partial"
    if status == "partial":
        doc["reason"] = state if state in ("failed", "cancelled") else "incomplete"
    return validate(doc)
