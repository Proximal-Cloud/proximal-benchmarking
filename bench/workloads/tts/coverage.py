"""Audit workload coverage and replay playback budgets from TTS waveform runs."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from bench.evidence.records import file_sha256


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit(manifest, runs):
    rows = read_rows(manifest)
    prompts = {row["prompt_id"]: row for row in rows}
    if len(prompts) != len(rows):
        raise ValueError("duplicate prompt ID in manifest")
    digest = file_sha256(manifest)
    issued, completed = set(), set()
    levels = []
    if len({run.resolve() for run in runs}) != len(runs):
        raise ValueError("duplicate run directory")
    for run in runs:
        info = json.loads((run / "summary.json").read_text())
        if info.get("workload_sha256", digest) != digest:
            raise ValueError(f"workload hash mismatch in {run}")
        path = run / "requests.jsonl"
        records = read_rows(path) if path.exists() else []
        groups = defaultdict(list)
        seen = set()
        for row in records:
            request_key = (row["users"], row["index"])
            if request_key in seen:
                raise ValueError(f"duplicate request index in {run}: {request_key}")
            seen.add(request_key)
            key = row["prompt_id"]
            if key not in prompts or any(
                row[k] != prompts[key][k]
                for k in ("seed", "text", "speaker", "language")
            ):
                raise ValueError(f"prompt mismatch in {run}: {key}")
            groups[row["users"]].append(row)
            issued.add(key)
            if "error" not in row:
                completed.add(key)
        saved = {level["users"]: level for level in info["levels"]}
        for users in sorted(saved.keys() | groups.keys()):
            rows = groups[users]
            good = [r for r in rows if "error" not in r]
            buffers = defaultdict(Counter)
            for r in good:
                for size, data in r.get("playback_by_buffer_s", {}).items():
                    onset = data["audible_start_s"]
                    timely = (
                        onset is not None
                        and onset + r["queue_s"] <= info["audible_budget_s"]
                    )
                    smooth = data["stall_s"] <= info["stall_budget_s"]
                    buffers[size].update(
                        measured=1,
                        on_time=int(timely),
                        within_stall_budget=int(smooth),
                        usable=int(timely and smooth),
                    )
            level = saved.get(users, {})
            if level and (
                level["issued"] != len(rows)
                or level["ok"] != len(good)
                or level["planned"] != len(prompts) * info["repeats"]
            ):
                raise ValueError(f"summary and request log disagree in {run}")
            levels.append(
                {
                    "run": str(run),
                    "run_id": info.get("run_id"),
                    "manifest_hash_recorded_at_run": "workload_sha256" in info,
                    "users": users,
                    "planned": len(prompts) * info["repeats"],
                    "issued": len(rows),
                    "complete": len(good),
                    "usable": sum(r["usable"] for r in rows),
                    "median_e2e_rtf": statistics.median(
                        r["e2e_s"] / r["audio_s"] for r in good
                    )
                    if good
                    else None,
                    "buffers_s": buffers,
                    "length_failures": sum(
                        "error" in r and r.get("finish_reason") == "length"
                        for r in rows
                    ),
                }
            )
    strata = {}
    for field in ("language", "usecase"):
        counters = defaultdict(Counter)
        for key, prompt in prompts.items():
            counters[prompt.get(field, "unspecified")].update(
                selected=1, issued=int(key in issued), completed=int(key in completed)
            )
        strata[field] = counters
    return {
        "manifest_sha256": digest,
        "selected_distinct": len(prompts),
        "issued_distinct": len(issued),
        "completed_distinct": len(completed),
        "coverage": strata,
        "levels": levels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.runs), indent=2))
