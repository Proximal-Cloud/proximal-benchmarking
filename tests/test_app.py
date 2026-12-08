#!/usr/bin/env python3
"""Web app test, no GPU needed (a few seconds): the API behind the Benchmark data,
Results and Machine screens.

    python tests/test_app.py          # needs: fastapi, httpx, pyyaml, aiohttp
"""
import json
import os
import shutil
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
    "lines": [
        {"line": "1. ASR (10 min)", "kind": "speech", "model": "indic-transcribe", "measured": "batch 8",
         "throughput": "40 s of audio per s", "gpu_s_per_student_day": 15.0, "slo_met": True, "checks": []},
        {"line": "3. OCR (10 pages)", "kind": "speech", "model": "indic-ocr", "measured": "4 workers",
         "throughput": "2 pages/s", "gpu_s_per_student_day": 80.0, "slo_met": False, "checks": []},
    ],
    "units": [{"line": "ASR", "model": "indic-transcribe", "unit": "minute of audio", "throughput": "40 s/s", "gpu_s_per_unit": 1.5}],
    "notes": ["a note"], "missing": ["3. OCR (10 pages)"]}))
(run_dir / "ocr.json").write_text(json.dumps({
    "bench": "ocr",
    "levels": [
        {"workers": 2, "pages": 4, "quality": {
            "region_cer": 0, "reference_chars": 12, "reference_regions": 3, "matched_regions": 3, "character_edits": 0}},
        {"workers": 4, "pages": 4, "quality": {"reference_chars": 0, "character_edits": 0}},
    ]}))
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
    saved = json.loads((run_dir / "report.json").read_text())
    ocr_line = next(l for l in d["summary"]["lines"] if l["line"].startswith("3. OCR"))
    assert ocr_line["slo_met"] is False and ocr_line["gpu_s_per_student_day"] == 80.0
    assert d["summary"]["total_usd_month_at_util"] == saved["total_usd_month_at_util"] == 1.5
    assert "3. OCR (10 pages)" in d["summary"]["slo_missed"]
    ocr = next(b for b in d["benchmarks"] if b["workload"] == "ocr")
    measured = [lv for lv in ocr["levels"] if lv.get("quality") and "region_cer" in lv["quality"]]
    absent = [lv for lv in ocr["levels"] if not lv.get("quality")]
    assert measured[0]["quality"]["region_cer"] == 0 and measured[0]["quality"]["workers"] == 2
    assert measured[0]["quality"]["reference_chars"] == 12 and measured[0]["quality"]["matched_regions"] == 3
    assert absent and all("region_cer" not in (lv.get("quality") or {}) for lv in absent)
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
    inputs_step = next(s for s in m["steps"] if s["key"] == "inputs")
    assert inputs_step["ok"] is False
    assert "ASR needs audio/manifest.tsv" in inputs_step["detail"]
    assert "Chatbot needs" in inputs_step["detail"]
    assert "OCR needs" not in inputs_step["detail"]
    # The case from the review: recordings and ShareGPT are there, but pages/ has no image the OCR benchmark reads.
    page = inputs / "pages" / "p1.png"
    for stand_in in ("p1.txt", "p1.bmp"):
        page.rename(inputs / "pages" / stand_in)
        assert machine._has_page_image() is False
        (inputs / "pages" / stand_in).rename(page)
    assert machine._has_page_image() is True
    assert machine._input_detail(True, False, True) == "OCR needs a page image in pages/"
    assert machine._input_detail(True, True, True) == str(inputs)

    from app import registry
    snap = Path(os.environ["DATA_ROOT"]) / "hf" / "hub" / "models--org--tiny" / "snapshots" / "sha"
    snap.mkdir(parents=True)
    (snap / "tokenizer.json").write_text("{}")
    (snap / "config.json").write_text("{}")
    assert registry.have_weights("org/tiny") is False
    (snap / "model.safetensors").write_bytes(b"x" * 1000)
    assert registry.have_weights("org/tiny") is False
    (snap / "model.safetensors").write_bytes(b"x" * 1_000_001)
    assert registry.have_weights("org/tiny") is True

    # From the review: TTS also needs its audio decoder in the cache, because runs are offline.
    hub = Path(os.environ["DATA_ROOT"]) / "hf" / "hub"

    def add_weights(repo):
        folder = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / "sha"
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(b"x" * 1_000_001)

    add_weights("bodhan-ai/indic-speak")
    tts_model = registry.load_registry()["models"]["indic-speak"]
    assert tts_model["downloaded"] is False
    assert tts_model["missing_repos"] == ["hubertsiuzdak/snac_24khz"]
    assert machine._weights_detail(tts_model) == "missing hubertsiuzdak/snac_24khz"
    add_weights("hubertsiuzdak/snac_24khz")
    tts_model = registry.load_registry()["models"]["indic-speak"]
    assert tts_model["downloaded"] is True and tts_model["missing_repos"] == []
    assert machine._weights_detail(tts_model) == "ok"
    for repo in ("bodhan-ai/indic-speak", "hubertsiuzdak/snac_24khz"):
        shutil.rmtree(hub / ("models--" + repo.replace("/", "--")))
    assert machine._weights_detail(registry.load_registry()["models"]["indic-speak"]) == "missing"

    meta = c.get("/api/meta").json()
    assert meta["this_machine"] == "cdac"
    assert meta["machines"]["cdac"]["source"] == "spec.yaml"
    spec_price = meta["machines"]["cdac"]["usd_per_gpu_hour"]

    r = c.put("/api/machines/cdac", json={"label": "Lab box", "usd_per_gpu_hour": "0.35"})
    assert r.status_code == 200, r.text
    assert r.json()["cdac"] == {**r.json()["cdac"], "label": "Lab box", "usd_per_gpu_hour": 0.35, "source": "set in the app"}
    priced = c.get("/api/runs/cdac-20260101-0900/detail").json()["summary"]
    assert priced["usd_per_gpu_hour"] == 0.2 and priced["total_usd_month_at_util"] == 1.5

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
    tts = next(w for w in d["workloads"] if w["key"] == "tts")
    assert tts["records"] == 12 and tts["defaults"] is True
    assert tts["by"]["language"]["hi"] == 6 and tts["samples"][0]["speaker"] and tts["samples"][0]["text"]
    assert "--texts" in tts["note"]

    assert c.get("/api/data/file", params={"path": "pages/p1.png"}).status_code == 200
    for bad in ("../../outside.png", "pages/../../../outside.png",str(tmp / "data" / "outside.png"), "pages/notes.txt", "pages/missing.png"):
        assert c.get("/api/data/file", params={"path": bad}).status_code == 404, bad

    # ---- the UI (503 with build instructions when web/dist isn't built)
    assert c.get("/").status_code in (200, 503)

print("WEB APP TEST PASSED")
