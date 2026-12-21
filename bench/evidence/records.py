"""Versioned evidence shared by standalone clients and plan runs."""
import hashlib
import json
import os
import subprocess
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def save_json(path, data):
    """Publish a complete checkpoint even if a reader polls the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        try:
            json.dump(data, f, indent=2, allow_nan=False, ensure_ascii=False)
            f.write("\n")
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


@lru_cache
def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).resolve().parent, text=True, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def run_record(workload, criteria, stop_condition):
    trial = str(uuid.uuid4())
    return dict(version=2, id=trial, run_id=os.getenv("BENCH_RUN_ID", trial),
                code_revision=revision(), started_at=time.time(), workload=workload,
                criteria=criteria, stop_condition=stop_condition,
                policy_sha256=digest(criteria), input_origin=os.getenv("BENCH_INPUT_ORIGIN"),
                devices=os.getenv("CUDA_VISIBLE_DEVICES") or os.getenv("ZE_AFFINITY_MASK"))


def index_result(path, data, final=True):
    run = data.get("run")
    if not run or run.get("version") != 2:
        return
    run["output"] = Path(path).name
    if final:
        run["finished_at"] = time.time()
    for key in ("workload_sha256", "manifest_sha256", "dataset_sha256", "seed", "input_origin"):
        if key in data:
            run[key] = data[key]
    model = data.get("model_dir") or data.get("repo") or data.get("model")
    if isinstance(model, str) and "/snapshots/" in model:
        run["model_revision"] = model.split("/snapshots/")[-1].split("/")[0]
    for i, row in enumerate(data.get("measurements", [])):
        row.setdefault("load_id", f"{run['id']}/{i}")
    for i, level in enumerate(data.get("levels", [])):
        level.setdefault("load_id", f"{run['id']}/{i}")
