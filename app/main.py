"""Benchmark web app: a thin FastAPI service over the benchmark config and inputs (roadmap 1.1).

    source scripts/env.sh
    scripts/run_app.sh                 # http://127.0.0.1:8000

Screens so far: Benchmark data, Results and Machine. The app has no sign-in yet and the benchmark
data includes research-only datasets, so keep it on 127.0.0.1 (reach it through an SSH
tunnel) until sign-in is added."""
from __future__ import annotations

import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import config, datasets, db, jobs, machine, results
from common import load_yaml  # noqa: E402

WEB = config.ROOT / "web" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start-up: make sure the results folder and the SQLite file exist, and index the run
    folders that are already there."""
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    db.connect()
    jobs.sync_index()
    yield


app = FastAPI(title="Proximal benchmarking", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


# ---------------------------------------------------------------- machine

def machines() -> dict:
    """Machine prices: spec.yaml's, overridden or extended by the ones set in the UI."""
    spec = load_yaml("spec.yaml")
    out = {k: {"label": v.get("label", k), "usd_per_gpu_hour": float(v["usd_per_gpu_hour"]), "source": "spec.yaml"}
           for k, v in (spec.get("machines") or {}).items()}
    for m in db.query("SELECT * FROM machines"):
        out[m["key"]] = {"label": m["label"] or out.get(m["key"], {}).get("label") or m["key"],
                         "usd_per_gpu_hour": m["usd_per_gpu_hour"], "source": "set in the app", "updated": m["updated"]}
    return out


_machine_cache = {"t": 0.0, "v": None}


def machine_check(fresh: bool = False) -> dict:
    """The machine check result. It shells out to the GPU tools, so it is cached for
    20 seconds; `fresh` skips the cache."""
    if fresh or time.time() - _machine_cache["t"] > 20:
        _machine_cache.update(t=time.time(), v=machine.check_machine())
    return _machine_cache["v"]


def this_machine() -> str | None:
    """One app drives one server: results from this app are priced as this machine."""
    return machine.this_machine(load_yaml("spec.yaml"))


@app.get("/api/meta")
def meta():
    """GET /api/meta: reference data the screens load once: machine prices, this server's
    machine key and the hardware tier names."""
    return {"machines": machines(), "this_machine": this_machine(), "tiers": machine.TIERS}


@app.get("/api/machine")
def machine_info(fresh: bool = False):
    """GET /api/machine: the machine check for the Machine screen: GPUs, driver, disk, hardware
    tier and which first-run steps are done. `fresh=true` runs the check again now."""
    return machine_check(fresh)


@app.put("/api/machines/{key}")
def set_machine(key: str, body: dict = Body(...)):
    """PUT /api/machines/{key}: set a machine's label and $ per GPU-hour. A price set here
    overrides spec.yaml's entry. Returns all machine prices."""
    key = re.sub(r"[^a-zA-Z0-9_.-]+", "-", key).strip("-.")[:60]
    try:
        price = float(body.get("usd_per_gpu_hour"))
    except (TypeError, ValueError):
        raise HTTPException(400, "Enter the price as a number of US$ per GPU-hour.")
    if not key or not 0 < price < 1000:
        raise HTTPException(400, "Give the machine a short name and a price above 0.")
    upsert_machine_query = (
        "INSERT INTO machines (key, label, usd_per_gpu_hour, updated) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(key) DO UPDATE SET label=excluded.label, usd_per_gpu_hour=excluded.usd_per_gpu_hour, updated=excluded.updated"
    )
    label = str(body.get("label") or "")[:120] or None
    db.execute(upsert_machine_query, (key, label, price, db.timestamp_now()))
    return machines()


@app.delete("/api/machines/{key}")
def unset_machine(key: str):
    """DELETE /api/machines/{key}: remove a price set in the app, so spec.yaml's entry
    (if any) shows again. Returns all machine prices."""
    db.execute("DELETE FROM machines WHERE key=?", (key,))     # spec.yaml's entry, if any, shows again
    return machines()


# ---------------------------------------------------------------- runs and results

def _run_or_404(rid: str) -> dict:
    """The run with this id from the run index, or a 404 error."""
    r = db.decode_run_row(db.query_one("SELECT * FROM runs WHERE id=?", (rid,)))
    if not r:
        raise HTTPException(404, "No such run.")
    return r


@app.get("/api/runs")
def list_runs():
    """GET /api/runs: the benchmark runs in the index, newest first, each with its summary."""
    jobs.sync_index()       # pick up run folders made on the command line since the last look
    return {"runs": [db.decode_run_row(r) for r in db.query("SELECT * FROM runs WHERE kind='benchmark' ORDER BY created DESC, id DESC LIMIT 500")]}


@app.get("/api/runs/{rid}/detail")
def run_detail(rid: str):
    """GET /api/runs/{rid}/detail: what the Results screen shows for one run: its summary,
    cost lines, per-unit costs, latency tables and notes."""
    r = _run_or_404(rid)
    d = results.detail(Path(r["dir"]))
    for b in d["benchmarks"]:
        b["samples"] = []   # sample outputs can quote research-only datasets; they come with the Detailed results screen
    d["row"] = r
    d["baseline"] = None    # baselines come with the Run history screen
    return d


@app.get("/api/runs/{rid}/report")
def run_report(rid: str):
    """GET /api/runs/{rid}/report: the run's self-contained HTML report (report.html)."""
    f = Path(_run_or_404(rid)["dir"]) / "report.html"
    if not f.exists():
        raise HTTPException(404, "This run has no report.")
    # The report is self-contained HTML with inline scripts; sandbox it away from the app's origin.
    return HTMLResponse(f.read_text(encoding="utf-8"), headers={"Content-Security-Policy": "sandbox allow-scripts"})


# ---------------------------------------------------------------- benchmark data

@app.get("/api/data")
def data():
    """GET /api/data: for each workload, its datasets, source and licence, record counts and
    sample records (the Benchmark data screen)."""
    return datasets.overview()


@app.get("/api/data/file")
def data_file(path: str):
    """GET /api/data/file?path=...: one audio or image sample from the benchmark inputs folder.
    Anything outside that folder, or of another file type, is refused."""
    f = datasets.safe_file(path)
    if not f:
        raise HTTPException(404, "No such file.")
    return FileResponse(f)


# ---------------------------------------------------------------- the React UI

if (WEB / "assets").exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/")
def index():
    """GET /: the built React UI, or build instructions when web/dist is missing."""
    if (WEB / "index.html").exists():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})
    return HTMLResponse("<h3>The UI isn't built yet.</h3><p>Run <code>cd web && npm install && npm run build</code>, "
                        "or use <code>scripts/run_app.sh</code>, which does it for you.</p>", status_code=503)
