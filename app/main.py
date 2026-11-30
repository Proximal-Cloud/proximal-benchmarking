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
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    db.conn()
    jobs.sync_index()
    yield


app = FastAPI(title="Proximal benchmarking", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


# ---------------------------------------------------------------- machine

def machines() -> dict:
    """Machine prices: spec.yaml's, overridden or extended by the ones set in the UI."""
    spec = load_yaml("spec.yaml")
    out = {k: {"label": v.get("label", k), "usd_per_gpu_hour": float(v["usd_per_gpu_hour"]), "source": "spec.yaml"}
           for k, v in (spec.get("machines") or {}).items()}
    for m in db.q("SELECT * FROM machines"):
        out[m["key"]] = {"label": m["label"] or out.get(m["key"], {}).get("label") or m["key"],
                         "usd_per_gpu_hour": m["usd_per_gpu_hour"], "source": "set in the app", "updated": m["updated"]}
    return out


_machine_cache = {"t": 0.0, "v": None}


def machine_check(fresh: bool = False) -> dict:
    if fresh or time.time() - _machine_cache["t"] > 20:
        _machine_cache.update(t=time.time(), v=machine.check())
    return _machine_cache["v"]


def this_machine() -> str | None:
    """One app drives one server: results from this app are priced as this machine."""
    return machine.this_machine(load_yaml("spec.yaml"))


@app.get("/api/meta")
def meta():
    return {"machines": machines(), "this_machine": this_machine(), "tiers": machine.TIERS}


@app.get("/api/machine")
def machine_info(fresh: bool = False):
    return machine_check(fresh)


@app.put("/api/machines/{key}")
def set_machine(key: str, body: dict = Body(...)):
    key = re.sub(r"[^a-zA-Z0-9_.-]+", "-", key).strip("-.")[:60]
    try:
        price = float(body.get("usd_per_gpu_hour"))
    except (TypeError, ValueError):
        raise HTTPException(400, "Enter the price as a number of US$ per GPU-hour.")
    if not key or not 0 < price < 1000:
        raise HTTPException(400, "Give the machine a short name and a price above 0.")
    db.ex("INSERT INTO machines (key, label, usd_per_gpu_hour, updated) VALUES (?,?,?,?) "
          "ON CONFLICT(key) DO UPDATE SET label=excluded.label, usd_per_gpu_hour=excluded.usd_per_gpu_hour, updated=excluded.updated",
          (key, str(body.get("label") or "")[:120] or None, price, db.now()))
    return machines()


@app.delete("/api/machines/{key}")
def unset_machine(key: str):
    db.ex("DELETE FROM machines WHERE key=?", (key,))     # spec.yaml's entry, if any, shows again
    return machines()


# ---------------------------------------------------------------- runs and results

def _run_or_404(rid: str) -> dict:
    r = db.run_row(db.one("SELECT * FROM runs WHERE id=?", (rid,)))
    if not r:
        raise HTTPException(404, "No such run.")
    return r


@app.get("/api/runs")
def list_runs():
    jobs.sync_index()       # pick up run folders made on the command line since the last look
    return {"runs": [db.run_row(r) for r in db.q("SELECT * FROM runs WHERE kind='benchmark' ORDER BY created DESC, id DESC LIMIT 500")]}


@app.get("/api/runs/{rid}/detail")
def run_detail(rid: str):
    r = _run_or_404(rid)
    d = results.detail(Path(r["dir"]))
    for b in d["benchmarks"]:
        b["samples"] = []   # sample outputs can quote research-only datasets; they come with the Detailed results screen
    d["row"] = r
    d["baseline"] = None    # baselines come with the Run history screen
    return d


@app.get("/api/runs/{rid}/report")
def run_report(rid: str):
    f = Path(_run_or_404(rid)["dir"]) / "report.html"
    if not f.exists():
        raise HTTPException(404, "This run has no report.")
    # The report is self-contained HTML with inline scripts; sandbox it away from the app's origin.
    return HTMLResponse(f.read_text(encoding="utf-8"), headers={"Content-Security-Policy": "sandbox allow-scripts"})


# ---------------------------------------------------------------- benchmark data

@app.get("/api/data")
def data():
    return datasets.overview()


@app.get("/api/data/file")
def data_file(path: str):
    f = datasets.safe_file(path)
    if not f:
        raise HTTPException(404, "No such file.")
    return FileResponse(f)


# ---------------------------------------------------------------- the React UI

if (WEB / "assets").exists():
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/")
def index():
    if (WEB / "index.html").exists():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})
    return HTMLResponse("<h3>The UI isn't built yet.</h3><p>Run <code>cd web && npm install && npm run build</code>, "
                        "or use <code>scripts/run_app.sh</code>, which does it for you.</p>", status_code=503)
