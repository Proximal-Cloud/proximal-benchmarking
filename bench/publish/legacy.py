"""Import approved aggregate ledgers only. Keep source identifiers local."""

import csv
import re
from collections import Counter, defaultdict
from datetime import datetime

from .contract import digest, identifier, read_json, validate
from .export import model


def inventory(folder):
    counts = Counter()
    seen = set()
    for f in folder.rglob("*.json"):
        if f.is_symlink() or not f.is_file() or f.stat().st_size > 128 * 1024**2:
            counts["unsafe_or_large"] += 1
            continue
        raw = f.read_bytes()
        try:
            data = read_json(raw)
        except ValueError:
            counts["invalid"] += 1
            continue
        sha = digest(raw)
        if sha in seen:
            counts["duplicate"] += 1
        elif f.name == "report.json":
            counts["report"] += 1
        elif isinstance(data, dict) and data.get("bench"):
            counts["workload"] += 1
        else:
            counts["other"] += 1
        seen.add(sha)
    return dict(counts)


def number(value, scale=1):
    return float(value) / scale if value else None


def count(value):
    return int(float(value)) if value and float(value).is_integer() else None


def ledger(path, audit=None):
    if (
        path.name
        not in (
            "cdac-tuning.csv",
            "intel-serving.csv",
            "intel-runs.csv",
            "cdac-runs.csv",
        )
        or path.is_symlink()
    ):
        raise ValueError("unsupported ledger")
    site = path.stem.split("-")[0]
    groups = defaultdict(list)
    skipped = 0
    with path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            task = (
                (r.get("task") or r.get("area") or r.get("workload", ""))
                .lower()
                .split(" ")[0]
            )
            task_label = (r.get("dataset", "") + " " + r.get("workload", "")).lower()
            if task in ("asr", "tts", "ocr"):
                domain = task
            elif task == "llm":
                domain = "short" if "sharegpt" in task_label else "socratic"
            else:
                skipped += 1
                if audit is not None:
                    audit.append(
                        {"line": reader.line_num, "excluded": "unsupported task"}
                    )
                continue
            if (
                r.get("workload") == "LLM correctness"
                or "synthetic" in task_label
                or r.get("unit") == "decoder calls"
                or r.get("status") == "not run"
            ):
                skipped += 1
                if audit is not None:
                    audit.append(
                        {
                            "line": reader.line_num,
                            "excluded": "synthetic, unmeasured or out of scope",
                        }
                    )
                continue
            stamp = (
                r.get("launch_utc")
                or r.get("measurement_date")
                or r.get("date")
                or None
            )
            if stamp and "T" in stamp:
                stamp = datetime.fromisoformat(stamp).strftime("%Y-%m-%dT%H:%M:%SZ")
            origin = r.get("trial") or r.get("source")
            if not origin:
                raise ValueError("missing trial reference")
            if audit is not None:
                audit.append(
                    {
                        "line": reader.line_num,
                        "id": identifier(
                            f"{path.stem}:{origin}:{domain}:{stamp}:{r.get('model')}"
                        ),
                    }
                )
            groups[(origin, domain, stamp, r.get("model"))].append(r)
    docs = []
    for (origin, domain, stamp, label), rows in groups.items():
        rid = identifier(f"{path.stem}:{origin}:{domain}:{stamp}:{label}")
        loads = []
        partial = False
        for r in rows:

            def val(*keys, r=r):
                return next((r[k] for k in keys if r.get(k)), None)

            devices = val("gpu_ids", "gpu")
            cards = (
                len(set(re.split("[,+]", devices)))
                if devices and re.fullmatch(r"\d+([,+]\d+)*", devices)
                else None
            )
            planned = count(val("planned"))
            issued = count(val("issued"))
            completed = count(val("completed"))
            axis = (
                "workers"
                if domain == "ocr"
                else "students"
                if domain == "socratic"
                else "clients"
            )
            latency = number(val("p95_total_s", "p95_s"))
            first = number(val("p95_first_s", "p95_audible_s"))
            if domain == "tts" and val("p95_definition") == "audible onset, valid only":
                first, latency = latency, None
            partial |= val("outcome", "status") in (
                "partial",
                "fault",
                "error",
                "interrupted",
                "failed",
            )
            load = count(
                val("load", "clients_or_workers", "workers", "clients", "batch")
            )
            rate = number(val("rate", "aggregate_per_s", "total_rate"))
            if val("rate_unit") == "estimated audio s/wall s":
                rate = first = None
            if val("batch") and not val(
                "load", "clients_or_workers", "workers", "clients"
            ):
                axis = "batch"
            row = {
                "load": load,
                "axis": axis if load else "unknown",
                "gpus": cards,
                "seconds": number(val("window_s", "duration_s", "wall_s")),
                "rate": rate,
                "planned": planned,
                "issued": issued,
                "completed": completed,
                "failed": count(val("failed", "errors")),
                "p95": latency,
                "p99": number(val("p99_total_s")),
                "first": first,
                "tpot": number(val("p95_ms_per_token", "p95_token_ms")),
                "wer": number(val("wer_pct"), 100),
                "cer": number(val("cer_pct", "region_cer_pct"), 100),
                "cache": number(val("cache_hits")),
                "playback": number(val("speed_median")),
                "matched": count(val("matched_regions")),
                "regions": count(val("reference_regions")),
            }
            loads.append(row)
        dataset = {
            "ReadNet + FLEURS": "ReadNet + FLEURS",
            "OmniDocBench EN20": "OmniDocBench",
            "ShareGPT V3": "ShareGPT",
            "Socratic": "Socratic",
            "Tutoring 12": "Tutoring prompts",
        }.get(rows[0].get("dataset"), "Unknown")
        trial = {
            "id": identifier(rid),
            "model": model(domain, label),
            "domain": domain,
            "dataset": dataset,
            "mode": "historical",
            "repeat": 1,
            "selected": 0 if len(loads) == 1 else None,
            "loads": loads,
        }
        docs.append(
            validate(
                {
                    "schema": 1,
                    "id": rid,
                    "requested": [domain],
                    "machine": site,
                    "origin": "legacy",
                    "status": "partial" if partial else "unknown",
                    "price": None,
                    "price_status": "unknown",
                    "started": stamp,
                    "reported": 1,
                    "revision": None,
                    "trials": [trial],
                }
            )
        )
    return docs, skipped
