"""Versioned evidence shared by standalone clients and plan runs."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path

from bench.core.config import ROOT
from bench.core.hardware import machine_info


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def load_json(path: Path):
    """Return None for missing or malformed result files."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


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


def exporter_python():
    """Return None for an in-process export, or the benchmark interpreter for model workers."""
    if sys.version_info >= (3, 12) and importlib.util.find_spec("atif"):
        return None
    return Path(os.environ.get("VENVS", "/data/tokenfactory/venvs")) / "bench/bin/python"


@lru_cache
def check_exporter(python):
    """Check the actual export environment before spending time on inference."""
    if python is None:
        mapping = importlib.import_module("bench.evidence.atif.mapping")
        mapping.v2.StepMetrics()
    else:
        if not python.is_file():
            raise RuntimeError("Missing ATIF environment. Run scripts/00_prep_machine.sh")
        subprocess.run([python, "-m", "bench.evidence.preflight"], cwd=ROOT, check=True, timeout=30)


def run_record(workload, criteria, stop_condition):
    check_exporter(exporter_python())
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


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def measurement(name, issued, completed, duration_s, *, checks, stop_reason, planned=None,
                unique_inputs=None, unit="requests"):
    """Record one measured cohort. None represents evidence the runner could not collect."""
    if False in checks.values():
        status = "failed"
    elif not issued or not completed or not checks or None in checks.values():
        status = "insufficient evidence"
    else:
        status = "qualified"
    return {"name": name, "unit": unit, "planned": planned, "issued": issued,
            "completed": completed, "unique_inputs": unique_inputs, "duration_s": duration_s,
            "checks": checks, "status": status, "stop_reason": stop_reason}


def write_result(path: str | os.PathLike, payload: dict, *, checkpoint=False) -> Path:
    index_result(path, payload)
    save_json(path, {"machine": machine_info(), **payload})
    if not checkpoint:
        publish_traces(path, payload)
    print(f"[saved] {path}")
    return Path(path)


def publish_traces(path, data):
    """Keep the SDK in the benchmark environment, including for Python 3.11 model workers."""
    python = exporter_python()
    path = Path(path).resolve()
    identity = str(uuid.UUID(data["run"]["id"]))
    output = path.parent / "traces" / identity
    if python is None:
        from bench.evidence.atif.mapping import export_result

        export_result(path, data, output)
    else:
        if not python.is_file():
            raise RuntimeError("ATIF requires the Python 3.12 benchmark environment. Run scripts/00_prep_machine.sh")
        subprocess.run([python, "-m", "bench.evidence.atif", path, "--result", "--out", output],
                       cwd=ROOT, check=True)
    print(f"[ATIF] {output / 'manifest.json'}")
