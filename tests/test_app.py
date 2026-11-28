#!/usr/bin/env python3
"""Web app test, no GPU needed (a few seconds): the API behind the Benchmark data and
Machine screens.

    python tests/test_app.py          # needs: fastapi, httpx, pyyaml, aiohttp
"""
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

inputs = tmp / "data" / "tokenfactory" / "bench-inputs"
(inputs / "pages").mkdir(parents=True)
(inputs / "pages" / "p1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
(inputs / "pages" / "notes.txt").write_text("not media")
(tmp / "data" / "outside.png").write_bytes(b"\x89PNG\r\n\x1a\n")

with TestClient(main.app) as c:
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
