"""Read benchmark artifacts for Results, Detailed results, History and Compare."""
from __future__ import annotations

import re
from pathlib import Path

from bench.core.config import load_yaml
from bench.evidence.records import load_json
from bench.reporting.protocol import PROTOCOL_VERSION
from bench.workloads.llm.scoring import rescore

from . import trajectories
from .comparison import NOISE, cost_change

METRIC_NAMES = {
    "ttft_s": "Time to first token",
    "ttft_ms": "Time to first token",
    "tpot_ms": "Time per output token",
    "e2e_s": "End-to-end latency",
    "e2el_ms": "End-to-end latency",
    "itl_ms": "Inter-token latency",
    "per_stream_output_tok_per_s": "Per-student output tokens/s",
    "latency_s": "Latency",
    "latency_batch1_s": "Latency per utterance (batch 1)",
    "stream_speed_x_realtime": "Stream speed vs playback",
    "ttfa_s": "Time to first audio",
}
LEVEL_KEYS = (
    ("concurrency", "{} at once"),
    ("workers", "{} model copies"),
    ("batch_size", "batch {}"),
)


def spec_now() -> dict:
    """config/spec.yaml as it is now; an empty dict if it can't be read."""
    try:
        return load_yaml("spec.yaml")
    except Exception:
        return {}


def _first_number(s) -> float | None:
    """The first number in a piece of text such as '290 out tok/s'; None when there is none."""
    m = re.search(r"[-+]?\d[\d,]*\.?\d*", str(s or ""))
    return float(m.group().replace(",", "")) if m else None


def _unit(key: str) -> str:
    """The unit a metric is shown in, taken from its key (ttft_s -> s, tpot_ms -> ms)."""
    return "ms" if key.endswith("_ms") else "s" if key.endswith("_s") and "per_s" not in key else \
        "tok/s" if "tok_per_s" in key else "x" if "realtime" in key else ""


def metric_tables(level: dict, n_fallback, p99_min: int) -> list[dict]:
    """p50 / p95 / p99 / mean / max for every latency metric in one load level (roadmap 1.4)."""
    out = []
    for k, v in level.items():
        if isinstance(v, dict) and ("p50" in v or "p95" in v):
            n = v.get("n", n_fallback)
            out.append({"key": k, "name": METRIC_NAMES.get(k, k.replace("_", " ")), "unit": _unit(k), "n": n,
                        **{p: v.get(p) for p in ("p50", "p95", "p99", "mean", "max")},
                        "p99_low_confidence": v.get("p99") is not None and (n is None or n < p99_min)})
    return out


def bench_title(name: str, d: dict) -> tuple[str, str, str | None]:
    """(workload key, title, model name) for a result file."""
    if name.startswith("socratic_"):
        return "socratic", "Socratic tutor sessions", d.get("target_name")
    if name.startswith("tutor_judge_"):
        return "socratic", "Tutor reply quality (judge model)", d.get("target_name")
    if name.startswith("public_"):
        return "chatbot_sharegpt", f"Chatbot ({d.get('dataset', 'public')})", d.get("target_name")
    titles = {
        "asr": ("asr", "ASR", "indic-transcribe"),
        "ocr": ("ocr", "OCR", "indic-ocr"),
        "tts_vllm": ("tts", "TTS, batched on vLLM", "indic-speak"),
        "tts_hf": ("tts", "TTS, one stream end to end", "indic-speak"),
    }
    return titles.get(name, (name, name, None))


def _level_quality(lv: dict) -> dict | None:
    """OCR region CER for one load level, plus who produced it and how much reference text it covered.

    Absent when the bench had no reference characters (it then omits region_cer). A CER of 0 is kept.
    """
    raw = lv.get("quality")
    if not isinstance(raw, dict) or "region_cer" not in raw:
        return None
    return {
        "region_cer": raw.get("region_cer"),
        "workers": lv.get("workers"),
        "reference_chars": raw.get("reference_chars"),
        "reference_regions": raw.get("reference_regions"),
        "matched_regions": raw.get("matched_regions"),
    }


def benchmarks(R: Path, p99_min: int) -> list[dict]:
    """One entry per benchmark result file in the run folder: its title, model, latency tables
    per load level, sample outputs and quality numbers."""
    out = []
    for f in sorted(R.glob("*.json")):
        if f.name in ("report.json", "run.json", "repeats.json"):
            continue
        d = load_json(f)
        if not isinstance(d, dict) or "bench" not in d:
            continue
        workload, title, model = bench_title(f.stem, d)
        levels = []
        for lv in d.get("levels") or d.get("throughput") or []:
            label = next((fmt.format(lv[k]) for k, fmt in LEVEL_KEYS if k in lv), "-")
            n = lv.get("completed") or lv.get("turns_completed_in_window") or lv.get("pages")
            scalars = {k: v for k, v in lv.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            timing = None
            if d["bench"] == "llm_sessions":
                policy = (d.get("run") or {}).get("criteria")
                m = rescore(lv, policy) if policy else lv.get("measurement") or {}
                if m.get("joint_passed") is not None:
                    worst = m.get("worst_client") or {}
                    cards = (d.get("target") or {}).get("gpus")
                    elapsed = m.get("duration_s")
                    timing = dict(issued=m.get("issued"), passed=m["joint_passed"],
                                  per_min=m.get("joint_passes_per_min"), worst_pass=worst.get("joint_passed"),
                                  worst_issued=worst.get("issued"), status=m.get("status"),
                                  gpu_seconds=cards * elapsed if cards and elapsed else None)
            levels.append({"label": label, "timing": timing, "metrics": metric_tables(lv, n, p99_min), "values": scalars,
                           "errors": lv.get("errors") or lv.get("failed") or 0, "quality": _level_quality(lv)})
        top = metric_tables(d, None, p99_min)     # e.g. ASR's batch-1 latency sits at the top level
        if top:
            levels.insert(0, {"label": "one request at a time", "metrics": top, "values": {}, "errors": 0})
        samples = list(d.get("samples") or [])
        for lv in d.get("levels") or []:
            for s in lv.get("samples") or []:
                samples.append({**s, "level": next((fmt.format(lv[k]) for k, fmt in LEVEL_KEYS if k in lv), "")})
        quality = {k: d[k] for k in ("wer", "cer") if d.get(k) is not None}
        if d.get("bench") == "tutor_judge" and d.get("score") is not None:
            quality["judge_score"] = d["score"]
        out.append({"file": f.name, "workload": workload, "title": title, "model": model, "levels": levels,
                    "trace": trajectories.summary(R, d),
                    "samples": samples, "quality": quality, "quality_by_lang": d.get("quality_by_lang"),
                    "demo_fixture": bool(d.get("demo_fixture")), "log": f.with_suffix(".log").name if f.with_suffix(".log").exists() else None})
    return out


def _quality_entry(workload: str, label: str, value: float, floor, lower_is_better: bool) -> dict:
    """One row of the quality table: a value, its floor from spec.yaml and which side of the floor it is on."""
    wrong_side = floor is not None and (value > floor if lower_is_better else value < floor)
    return {"workload": workload, "label": label, "value": value, "floor": floor, "lower_is_better": lower_is_better,
            "below_floor": wrong_side}


def _tts_intelligibility(R: Path) -> dict | None:
    """Word and character error rate of an ASR transcript of the TTS audio, over every scored clip.

    Read from <run>/tts_intelligibility/quality.json, which bench/workloads/tts/intelligibility.py writes."""
    d = load_json(R / "tts_intelligibility" / "quality.json") or {}
    groups = [g for g in d.get("groups") or [] if g.get("words")]
    words, chars = sum(g["words"] for g in groups), sum(g.get("chars", 0) for g in groups)
    if not words:
        return None
    return {"wer": sum(g.get("word_edits", 0) for g in groups) / words,
            "cer": sum(g.get("char_edits", 0) for g in groups) / chars if chars else None}


def quality(R: Path, floors: dict) -> dict:
    """One quality number per workload where a measure exists, checked against its floor (roadmap 1.2):
    ASR error rates, TTS intelligibility when it was scored, and the tutor judge score per model."""
    floors = floors or {}
    asr = load_json(R / "asr.json") or {}
    q = {}
    for key, label in (("wer", "word error rate"), ("cer", "character error rate")):
        if asr.get(key) is not None:
            q[f"asr_{key}"] = _quality_entry("ASR", f"ASR {label}", asr[key], floors.get(f"asr_{key}_max"), True)
    tts = _tts_intelligibility(R) or {}
    for key, label in (("wer", "word error rate"), ("cer", "character error rate")):
        if tts.get(key) is not None:
            q[f"tts_{key}"] = _quality_entry("TTS", f"TTS intelligibility: {label} of an ASR transcript of the audio",
                                             tts[key], floors.get(f"tts_{key}_max"), True)
    for f in sorted(R.glob("tutor_judge_*.json")):
        d = load_json(f) or {}
        if d.get("score") is None:
            continue
        draft = " (draft rubric)" if (d.get("rubric") or {}).get("draft") else ""
        q[f.stem] = _quality_entry("Socratic tutor", f"Tutor reply quality, judge score{draft}: {d.get('target_name') or f.stem}",
                                   d["score"], floors.get("tutor_judge_min"), False)
    return q


def summary(R: Path) -> dict | None:
    """The numbers the history list and the compare page need. None if the run has no report."""
    rep = load_json(R / "report.json")
    if not rep:
        return None
    run = load_json(R / "run.json") or {}
    setup = run.get("setup") or {}
    spec = rep.get("spec") or {}
    lines = []
    for r in rep.get("lines") or []:
        lines.append({k: r.get(k) for k in ("line", "kind", "model", "measured", "throughput", "gpu_s_per_student_day",
                                            "usd_day_compute", "usd_month_at_util", "api_usd_month", "slo_met", "checks",
                                            "ttft_p95_s", "tpot_p95_ms", "cache_hit_rate", "latency_p95_s", "wer",
                                            "stream_speed_p5_x", "target")}
                     | {"throughput_value": r.get("throughput_value", _first_number(r.get("throughput"))) if r.get("gpu_s_per_student_day") is not None else None})
    q = quality(R, spec.get("quality_floors"))
    plan = run.get("plan") or {}
    return {
        "protocols": rep.get("protocols") if rep.get("protocol_version") == PROTOCOL_VERSION else None,
        "gpu_seconds_per_day": rep.get("gpu_seconds_per_day"),
        "profiles": {k: plan.get(k) for k in ("profile", "compaction", "mode", "cells", "judge")},
        "policy": spec.get("slo"), "volumes": spec.get("student_day"),
        "quality_basis": [spec.get("quality_floors"), sorted(q)],
        "total_usd_month_at_util": rep.get("total_usd_month_at_util"),
        "total_usd_month_pure_compute": rep.get("total_usd_month_pure_compute"),
        "usd_per_gpu_hour": (rep.get("pricing") or {}).get("usd_per_gpu_hour"),
        "machine": (rep.get("pricing") or {}).get("machine"), "machine_label": (rep.get("pricing") or {}).get("label"),
        "utilization": (spec.get("gpu") or {}).get("utilization"),
        "days_per_month": (spec.get("billing") or {}).get("days_per_month"),
        "target_usd_per_student_month": (spec.get("billing") or {}).get("target_usd_per_student_month"),
        "lines": lines, "missing": rep.get("missing") or [], "quality": q,
        "below_floor": [v["label"] for v in q.values() if v["below_floor"]],
        "slo_missed": [r["line"] for r in lines if r["slo_met"] is False],
        "tier": setup.get("tier"), "tier_label": setup.get("tier_label"), "demo": (run.get("plan") or {}).get("engine") == "demo",
        "code_version": setup.get("code_version"),
    }


def detail(R: Path) -> dict:
    """Everything the app shows for one run folder: the summary, report lines, the spec it was
    costed with, latency tables and log names."""
    rep = load_json(R / "report.json") or {}
    run = load_json(R / "run.json") or {}
    spec = rep.get("spec") or spec_now()
    p99_min = int((spec.get("report") or {}).get("p99_min_samples", 1000))
    return {
        "summary": summary(R), "run": run, "repeats": load_json(R / "repeats.json"),
        "report": {k: rep.get(k) for k in ("pricing", "lines", "units", "llm_comparison", "notes", "missing")},
        "spec": {k: spec.get(k) for k in ("student_day", "billing", "gpu", "slo", "report", "machines")},
        "p99_min_samples": p99_min,
        "benchmarks": benchmarks(R, p99_min),
        "has_report_html": (R / "report.html").exists(),
        "logs": sorted(f.name for f in R.glob("*.log")),
    }


# ---------------------------------------------------------------- compare two runs

def _comparison_row(group, metric, a, b, unit="", lower_is_better=True, fmt="num"):
    """One row of the compare table: the two values, the relative change, and which run is
    better (None when the change is within noise)."""
    delta = None if a in (None, 0) or b is None else (b - a) / abs(a)
    better = None
    if delta is not None and abs(delta) >= NOISE:
        better = "b" if (delta < 0) == lower_is_better else "a"
    return {"group": group, "metric": metric, "a": a, "b": b, "delta": delta, "better": better, "unit": unit,
            "lower_is_better": lower_is_better, "fmt": fmt}


def compare(A: Path, B: Path) -> dict:
    """Two runs side by side: the change in cost, speed and quality (roadmap 1.5). A is the 'before'."""
    sa, sb = summary(A), summary(B)
    if not sa or not sb:
        return {"error": "both runs need a finished report"}
    change = cost_change(sb, sa)
    rows = [
        _comparison_row("Cost", "$ per student-month at the planning utilization", change.get("baseline_month", sa["total_usd_month_at_util"]), change.get("month", sb["total_usd_month_at_util"]), "$", True, "usd"),
        _comparison_row("Cost", "$ per student-month, pure compute", change.get("baseline_pure", sa["total_usd_month_pure_compute"]), change.get("pure", sb["total_usd_month_pure_compute"]), "$", True, "usd"),
    ]
    la, lb = {r["line"].split(" (")[0]: r for r in sa["lines"]}, {r["line"].split(" (")[0]: r for r in sb["lines"]}
    for name in list(la) + [n for n in lb if n not in la]:
        a, b = la.get(name) or {}, lb.get(name) or {}
        rows.append(_comparison_row("Cost", f"{name}: GPU-seconds per student-day", a.get("gpu_s_per_student_day"), b.get("gpu_s_per_student_day"), "GPU-s"))
        rows.append(_comparison_row("Speed", f"{name}: throughput at the operating point", a.get("throughput_value"), b.get("throughput_value"),
                         (a.get("throughput") or b.get("throughput") or "").lstrip("RTFx0123456789., "), False))
        for key, label, unit, lower in (("ttft_p95_s", "time to first token p95", "s", True),
                                        ("tpot_p95_ms", "time per output token p95", "ms", True),
                                        ("latency_p95_s", "latency p95", "s", True),
                                        ("stream_speed_p5_x", "slowest 5% of streams vs playback", "x", False),
                                        ("cache_hit_rate", "cache hit rate", "", False)):
            if a.get(key) is not None or b.get(key) is not None:
                rows.append(_comparison_row("Speed", f"{name}: {label}", a.get(key), b.get(key), unit, lower, "pct" if key == "cache_hit_rate" else "num"))
    for key in list(sa["quality"]) + [k for k in sb["quality"] if k not in sa["quality"]]:
        qa, qb = sa["quality"].get(key) or {}, sb["quality"].get(key) or {}
        rows.append(_comparison_row("Quality", qa.get("label") or qb.get("label"), qa.get("value"), qb.get("value"), "",
                                    (qa or qb).get("lower_is_better", True), "pct")
                    | {"below_floor": {"a": bool(qa.get("below_floor")), "b": bool(qb.get("below_floor"))},
                       "floor": qb.get("floor", qa.get("floor"))})

    ra, rb = load_json(A / "run.json") or {}, load_json(B / "run.json") or {}
    setup_a, setup_b = ra.get("setup") or {}, rb.get("setup") or {}

    def flat(run, s):
        """A run's setup as flat key -> text pairs, so two runs can be compared line by line."""
        models = {f"model {k}": f"{v.get('repo')} @ {(v.get('revision') or '?')[:12]}" for k, v in (s.get("models") or {}).items()}
        plan = run.get("plan") or {}
        return {"code version": (s.get("code_version") or "?") + (" (uncommitted changes)" if s.get("code_dirty") else ""),
                "engine": f"{s.get('engine') or '?'} {s.get('engine_version') or ''}".strip(), "hardware tier": s.get("tier_label"),
                "GPUs": ", ".join(sorted({g["name"] for g in s.get("gpus") or []})) or None, "driver": s.get("driver"),
                "mode": plan.get("mode"), "session profile": s.get("profile"), "repeats": plan.get("repeats"),
                "history compaction": "on" if s.get("compaction", True) else "off",
                "tutor judge": "on" if s.get("judge") else "off",
                **{f"serving: {k}": v for k, v in (s.get("serving") or {}).items()}, **models}
    fa, fb = flat(ra, setup_a), flat(rb, setup_b)
    setup = [{"key": k, "a": fa.get(k), "b": fb.get(k), "changed": fa.get(k) != fb.get(k)} for k in list(fa) + [k for k in fb if k not in fa]]
    warnings = []
    if change["delta"] is None:
        for row in rows:
            row.update(better=None, delta=None)
        warnings.append(change["note"] or "No comparable baseline cost.")
    if sa["usd_per_gpu_hour"] != sb["usd_per_gpu_hour"] or sa["utilization"] != sb["utilization"] or sa["days_per_month"] != sb["days_per_month"]:
        warnings.append("The runs are priced differently. Comparable totals use A's hourly rate, utilization and billing days.")
    if sa.get("tier") is not None and sb.get("tier") is not None and sa["tier"] != sb["tier"]:
        warnings.append("The runs are on different hardware tiers, so speed changes mix hardware and software.")
    if sa["demo"] or sb["demo"]:
        warnings.append("At least one run used the demo engine (mock server + stored results); its numbers are not real measurements.")
    for s, tag in ((sa, "A"), (sb, "B")):
        if s["below_floor"]:
            warnings.append(f"Run {tag} is below its quality floor: {', '.join(s['below_floor'])}. A change that drops below the floor doesn't ship.")
    return {"rows": rows, "setup": setup, "warnings": warnings, "a": sa, "b": sb}
