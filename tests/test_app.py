#!/usr/bin/env python3
"""Web app test, no GPU needed (a few seconds): the API behind the Benchmark data,
Results and Machine screens.

    python tests/test_app.py          # needs: fastapi, httpx, pyyaml, aiohttp
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tmp = Path(tempfile.mkdtemp(prefix="benchapp-"))
os.environ.update(DATA_ROOT=str(tmp / "data"), BENCH_RESULTS=str(tmp / "results"), BENCH_MACHINE="cdac")
for k in ("TF_HOME", "HF_HOME", "VENVS", "INPUTS", "BENCH_DB"):
    os.environ.pop(k, None)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402

# An Intel (XPU) machine is recognised through bench/common.py's detection, like an NVIDIA one.
import common  # noqa: E402
from app import machine  # noqa: E402

_saved = {name: getattr(common, name, None) for name in ("gpu_backend", "xpu_device_lines")}
common.gpu_backend = lambda: "xpu"
common.xpu_device_lines = lambda: ["0, Intel(R) Arc(TM) Pro B70 Graphics, 32768 MiB, 1.6.1", "1, Intel XPU, unknown, unknown"]
intel = machine.detect_gpus()
assert [(g["name"], g["backend"], g["memory_gb"], g["driver"], g["tier"]) for g in intel] == [
    ("Intel(R) Arc(TM) Pro B70 Graphics", "xpu", 32.0, "1.6.1", 0), ("Intel XPU", "xpu", None, None, 0)], intel
assert machine.check_machine()["gpu_backend"] == "xpu" and machine.check_machine()["steps"][0]["ok"]
common.gpu_backend = lambda: "none"
assert machine.detect_gpus() == []
for name, value in _saved.items():
    if value is None:
        delattr(common, name)
    else:
        setattr(common, name, value)

inputs = tmp / "data" / "tokenfactory" / "bench-inputs"
(inputs / "pages").mkdir(parents=True)
(inputs / "pages" / "p1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
(inputs / "pages" / "notes.txt").write_text("not media")
(tmp / "data" / "outside.png").write_bytes(b"\x89PNG\r\n\x1a\n")

# A finished run folder as scripts/run_all.sh leaves it, plus two folders the index must skip.
run_dir = tmp / "results" / "cdac-20260101-0900"
run_dir.mkdir(parents=True)
(run_dir / "report.json").write_text(json.dumps({
    "pricing": {"machine": "cdac", "label": "C-DAC test box", "usd_per_gpu_hour": 0.2},
    "spec": {"gpu": {"utilization": 0.3}, "billing": {"days_per_month": 30, "target_usd_per_student_month": 2.0}},
    "total_usd_month_at_util": 1.5, "total_usd_month_pure_compute": 0.45,
    "lines": [{"line": "1. ASR (10 min)", "kind": "asr", "model": "indic-transcribe", "measured": "batch 8",
               "throughput": "40 s of audio per s", "gpu_s_per_student_day": 15.0, "slo_met": True, "checks": []}],
    "units": [{"line": "ASR", "model": "indic-transcribe", "unit": "minute of audio", "throughput": "40 s/s", "gpu_s_per_unit": 1.5}],
    "notes": ["a note"], "missing": ["3. OCR (10 pages)"]}))
(run_dir / "asr.json").write_text(json.dumps({
    "bench": "asr", "wer": 0.12, "latency_batch1_s": {"p50": 0.2, "p95": 0.4, "p99": 0.5, "mean": 0.25, "max": 0.6, "n": 50},
    "samples": [{"reference": "text from a research-only dataset", "hypothesis": "text"}]}))
(run_dir / "report.html").write_text("<h1>report</h1>")
(tmp / "results" / "cdac-unfinished").mkdir()                    # no report.json yet
(tmp / "results" / "_setup").mkdir()

with TestClient(main.app) as c:
    # ---- Results screen
    runs = c.get("/api/runs").json()["runs"]
    assert [r["id"] for r in runs] == ["cdac-20260101-0900"], runs
    assert runs[0]["source"] == "cli" and runs[0]["machine"] == "cdac" and runs[0]["status"] == "done"
    assert runs[0]["summary"]["total_usd_month_at_util"] == 1.5 and runs[0]["summary"]["missing"] == ["3. OCR (10 pages)"]

    d = c.get("/api/runs/cdac-20260101-0900/detail").json()
    assert d["row"]["id"] == "cdac-20260101-0900" and d["baseline"] is None
    assert d["summary"]["lines"][0]["gpu_s_per_student_day"] == 15.0 and d["summary"]["machine_label"] == "C-DAC test box"
    assert d["summary"]["quality"]["asr_wer"]["value"] == 0.12
    assert d["report"]["units"][0]["gpu_s_per_unit"] == 1.5 and d["report"]["notes"] == ["a note"]
    asr = d["benchmarks"][0]
    assert asr["title"] == "ASR" and asr["samples"] == [], asr                 # dataset text is never sent
    assert asr["levels"][0]["metrics"][0]["p99_low_confidence"] is True       # only 50 samples
    assert "research-only" not in json.dumps(d)

    r = c.get("/api/runs/cdac-20260101-0900/report")
    assert r.status_code == 200 and r.headers["content-security-policy"] == "sandbox allow-scripts"
    for missing in ("/api/runs/nope/detail", "/api/runs/cdac-unfinished/detail", "/api/runs/nope/report"):
        assert c.get(missing).status_code == 404, missing

    # ---- Machine screen
    m = c.get("/api/machine").json()
    assert {"host", "gpus", "gpu_count", "tier_label", "disk_free_gb", "steps"} <= m.keys(), m.keys()
    assert {s["key"] for s in m["steps"]} >= {"gpus", "disk", "hf", "models", "inputs"}

    meta = c.get("/api/meta").json()
    assert meta["this_machine"] == "cdac"
    assert meta["machines"]["cdac"]["source"] == "spec.yaml"
    spec_price = meta["machines"]["cdac"]["usd_per_gpu_hour"]

    r = c.put("/api/machines/cdac", json={"label": "Lab box", "usd_per_gpu_hour": "0.35"})
    assert r.status_code == 200, r.text
    assert r.json()["cdac"] == {**r.json()["cdac"], "label": "Lab box", "usd_per_gpu_hour": 0.35, "source": "set in the app"}

    r = c.put("/api/machines/my box!", json={"usd_per_gpu_hour": 1.5})
    assert r.status_code == 200 and r.json()["my-box"]["label"] == "my-box", r.text
    for bad in ({"usd_per_gpu_hour": 0}, {"usd_per_gpu_hour": "abc"}, {}):
        assert c.put("/api/machines/x", json=bad).status_code == 400, bad

    r = c.delete("/api/machines/cdac").json()
    assert r["cdac"]["source"] == "spec.yaml" and r["cdac"]["usd_per_gpu_hour"] == spec_price
    assert "my-box" in c.get("/api/meta").json()["machines"]

    # ---- Benchmark data screen
    d = c.get("/api/data").json()
    assert d["inputs_dir"] == str(inputs)
    assert [w["key"] for w in d["workloads"]] == ["asr", "tts", "ocr", "chatbot_sharegpt", "socratic"]
    soc = d["workloads"][-1]
    assert soc["available"] and soc["profiles"] and len(soc["samples"]) == 3, soc

    assert c.get("/api/data/file", params={"path": "pages/p1.png"}).status_code == 200
    for bad in ("../../outside.png", "pages/../../../outside.png",str(tmp / "data" / "outside.png"), "pages/notes.txt", "pages/missing.png"):
        assert c.get("/api/data/file", params={"path": bad}).status_code == 404, bad

    # ---- the UI (503 with build instructions when web/dist isn't built)
    assert c.get("/").status_code in (200, 503)

print("WEB APP TEST PASSED")
