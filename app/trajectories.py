"""Page through numeric trace evidence without serving content or arbitrary files."""

import json
from pathlib import Path
from uuid import UUID

from bench.evidence.atif.mapping import NS, number
from bench.evidence.records import load_json

PAGE_SIZE = 20


def trace_dir(root: Path, trial: UUID):
    folder = root / "traces" / str(trial)
    if folder.parent.is_symlink() or folder.is_symlink():
        raise FileNotFoundError
    return folder


def summary(root, result):
    try:
        trial = UUID((result.get("run") or {}).get("id", ""))
        path = trace_dir(root, trial) / "manifest.json"
    except (TypeError, AttributeError, ValueError, FileNotFoundError):
        return None
    data = None if path.is_symlink() else load_json(path)
    if not isinstance(data, dict) or data.get("schema") != "ATIF-v2.0":
        return None
    if not all(type(data.get(k)) is int and data[k] >= 0 for k in ("steps", "trajectories")):
        return None
    if not isinstance(data.get("unavailable"), list):
        return None
    return dict(
        trial=str(trial),
        steps=data["steps"],
        trajectories=data["trajectories"],
        unavailable=len(data["unavailable"]),
    )


def page(root, trial, offset):
    path = trace_dir(root, trial) / "trajectories.atif.jsonl"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError
    rows = []
    session = 0
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["type"] == "trajectory":
                session += 1
            if record["type"] != "step":
                continue
            if offset:
                offset -= 1
                continue
            step = record["step"]
            if type(step.get("step_id")) is not int:
                raise ValueError("Expected a numeric ATIF step ID")
            ext = (step.get("extensions") or {}).get(NS, {})
            metrics = step.get("metrics") or {}
            values = {}
            for key in (
                "duration_ms",
                "time_to_first_token_ms",
                "input_tokens",
                "output_tokens",
                "tpot_ms",
                "audio_s",
                "cost_usd",
                "load_wer",
                "stall_s",
                "wer",
                "region_cer",
                "score",
                "load_index",
            ):
                value = metrics.get(key, ext.get(key))
                if number(value):
                    values[key] = value
            outcome = ext.get("outcome")
            if outcome not in ("completed", "timed_out", "cancelled", "errored"):
                outcome = "unknown"
            rows.append(dict(session=session, step=step["step_id"], outcome=outcome, **values))
            if len(rows) == PAGE_SIZE:
                break
    return dict(rows=rows, page_size=PAGE_SIZE)
