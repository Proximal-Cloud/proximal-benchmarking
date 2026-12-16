"""Benchmark web app: a thin FastAPI service over bench/*.py (roadmap 1.1).

    source scripts/env.sh
    scripts/run_app.sh                 # http://<host>:8000

It starts the benchmarks as background jobs, reads the JSON they already write,
and serves the React UI from web/dist."""
from __future__ import annotations

import hmac
import json
import time
import urllib.parse
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import auth, config, datasets, db, jobs, machine, plan as planmod, registry, results
from common import load_yaml  # noqa: E402

WEB = config.ROOT / "web" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start-up: make sure the results folder and the SQLite file exist, index the run folders
    that are already there and start the job runner. Shutdown: stop the job runner."""
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    db.connect()
    jobs.sync_index()
    jobs.runner.start()
    if not db.query_one("SELECT id FROM users LIMIT 1"):
        print(f"\n  First run: open the app and create the admin account with setup code  {auth.SETUP_CODE}\n", flush=True)
    yield
    jobs.runner.shutdown()


app = FastAPI(title="Proximal benchmarking", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
user_dep = Depends(auth.current_user)
run_dep = Depends(auth.need("can_run"))
data_dep = Depends(auth.need("can_view_datasets"))
admin_dep = Depends(auth.need("admin"))


@app.exception_handler(planmod.PlanError)
async def plan_error(request: Request, e: planmod.PlanError):
    """Turn a PlanError raised in any route into a 400 response with the message as `detail`."""
    return JSONResponse({"detail": str(e)}, status_code=400)


# ---------------------------------------------------------------- auth

@app.get("/api/state")
def state(request: Request):
    """GET /api/state: what the UI needs before anyone signs in: whether the first admin still has
    to be created, the signed-in user (null when there is none) and whether Google sign-in is on.
    Open to everyone."""
    try:
        user = auth.current_user(request)
    except HTTPException:
        user = None
    return {"needs_setup": not db.query_one("SELECT id FROM users LIMIT 1"), "user": user, "google": auth.google_enabled()}


def _set_cookie(resp: Response, token: str):
    """Put the session cookie on a response: HTTP-only, same-site strict, lasting SESSION_HOURS."""
    resp.set_cookie(auth.COOKIE, token, max_age=int(config.SESSION_HOURS * 3600), httponly=True, samesite="strict",
                    secure=config.COOKIE_SECURE, path="/")


@app.post("/api/auth/setup")
def first_admin(resp: Response, body: dict = Body(...)):
    """POST /api/auth/setup: create the first admin account and sign it in. Returns the user.
    Open to whoever has the setup code from the server log, and only while no account exists."""
    if db.query_one("SELECT id FROM users LIMIT 1"):
        raise HTTPException(409, "The admin account already exists. Sign in instead.")
    if body.get("code") != auth.SETUP_CODE:
        raise HTTPException(403, "Wrong setup code. It is printed in the server log when the app starts.")
    auth.create_user(body.get("email"), body.get("password"), body.get("name") or "", role="admin")
    token, user = auth.login(body.get("email"), body.get("password"))
    _set_cookie(resp, token)
    return user


@app.post("/api/auth/login")
def login(resp: Response, body: dict = Body(...)):
    """POST /api/auth/login: sign in with email and password. Sets the session cookie and returns the user."""
    token, user = auth.login(body.get("email"), body.get("password"))
    _set_cookie(resp, token)
    return user


@app.get("/api/auth/google")
def google_start():
    """GET /api/auth/google: start Google sign-in. Returns a redirect to Google's sign-in page and
    sets a 10-minute cookie holding the state and nonce. 404 when Google sign-in isn't set up."""
    if not auth.google_enabled():
        raise HTTPException(404, "Google sign-in isn't set up on this server.")
    url, value = auth.google_start()
    resp = RedirectResponse(url, status_code=302)
    # Lax, not strict: the browser must send it back on the redirect from Google.
    resp.set_cookie(auth.OAUTH_COOKIE, value, max_age=600, httponly=True, samesite="lax", secure=config.COOKIE_SECURE,
                    path="/api/auth/google")
    return resp


@app.get("/api/auth/google/callback")
def google_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    """GET /api/auth/google/callback: where Google sends the browser back after sign-in. Checks the
    state and the identity, then returns a redirect to / with the session cookie set, or a
    redirect to /?login_error=... when the sign-in fails."""
    def fail(msg: str) -> RedirectResponse:
        """A redirect to the UI with the message as login_error, clearing the sign-in cookie."""
        r = RedirectResponse("/?" + urllib.parse.urlencode({"login_error": msg}), status_code=302)
        r.delete_cookie(auth.OAUTH_COOKIE, path="/api/auth/google")
        return r
    if not auth.google_enabled():
        raise HTTPException(404, "Google sign-in isn't set up on this server.")
    saved_state, _, nonce = request.cookies.get(auth.OAUTH_COOKIE, "").partition(".")
    if error:
        return fail("Google sign-in was cancelled.")
    if not code or not saved_state or not hmac.compare_digest(state, saved_state):
        return fail("The sign-in took too long or came from another tab. Try again.")
    try:
        token, _ = auth.google_login(auth.google_claims(code, nonce))
    except HTTPException as e:
        return fail(str(e.detail))
    resp = RedirectResponse("/", status_code=302)
    resp.delete_cookie(auth.OAUTH_COOKIE, path="/api/auth/google")
    _set_cookie(resp, token)
    return resp


@app.post("/api/auth/logout")
def logout(request: Request, resp: Response):
    """POST /api/auth/logout: end the session and clear its cookie. Returns {"ok": true}."""
    auth.logout(request)
    resp.delete_cookie(auth.COOKIE, path="/")
    return {"ok": True}


@app.post("/api/me/password")
def change_password(body: dict = Body(...), user: dict = user_dep):
    """POST /api/me/password: the signed-in user changes their own password, giving the current
    one. Returns {"ok": true}."""
    row = db.query_one("SELECT * FROM users WHERE id=?", (user["id"],))
    if not auth.verify_password(body.get("current") or "", row["pw_hash"]):
        raise HTTPException(403, "The current password is wrong.")
    auth.check_password_rules(body.get("new"))
    db.execute("UPDATE users SET pw_hash=? WHERE id=?", (auth.hash_password(body["new"]), user["id"]))
    return {"ok": True}


@app.get("/api/users")
def users(_: dict = admin_dep):
    """GET /api/users: every account with its effective permissions, and the employee email
    domains. Admins only."""
    return {"users": [auth.public(u) for u in db.query("SELECT * FROM users ORDER BY email")],
            "employee_domains": config.EMPLOYEE_DOMAINS}


@app.post("/api/users")
def add_user(body: dict = Body(...), _: dict = admin_dep):
    """POST /api/users: create an account; without a password it is a Google sign-in account.
    Returns the new user. Admins only."""
    role = "admin" if body.get("role") == "admin" else "user"
    # No password = the person signs in with Google (only when Google sign-in is set up).
    return auth.create_user(body.get("email"), body.get("password") or None, body.get("name") or "", role)


@app.patch("/api/users/{uid}")
def edit_user(uid: int, body: dict = Body(...), me: dict = admin_dep):
    """PATCH /api/users/{uid}: change an account's permission grants, role, active flag or password.
    Deactivating it or setting a password ends its sessions. Returns the updated user.
    Admins only, and an admin can't change their own role or deactivate themselves."""
    u = db.query_one("SELECT * FROM users WHERE id=?", (uid,))
    if not u:
        raise HTTPException(404, "No such user.")
    for col in ("can_run", "can_view_datasets"):       # true / false = explicit grant; null = back to the domain default
        if col in body:
            db.execute(f"UPDATE users SET {col}=? WHERE id=?", (None if body[col] is None else int(bool(body[col])), uid))
    if "role" in body or "active" in body:
        if uid == me["id"]:
            raise HTTPException(400, "You can't change your own role or deactivate yourself.")
        if "role" in body:
            db.execute("UPDATE users SET role=? WHERE id=?", ("admin" if body["role"] == "admin" else "user", uid))
        if "active" in body:
            db.execute("UPDATE users SET active=? WHERE id=?", (int(bool(body["active"])), uid))
            if not body["active"]:
                db.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
    if body.get("password"):
        auth.check_password_rules(body["password"])
        db.execute("UPDATE users SET pw_hash=? WHERE id=?", (auth.hash_password(body["password"]), uid))
        db.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
    return auth.public(db.query_one("SELECT * FROM users WHERE id=?", (uid,)))


# ---------------------------------------------------------------- machines, registry, plans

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
    """One app drives one server: every run started here is priced as this machine."""
    return machine.this_machine(load_yaml("spec.yaml"))


@app.get("/api/meta")
def meta(_: dict = user_dep):
    """GET /api/meta: reference data the screens load once: the model registry, machine prices,
    this server's machine key, saved plans, run options and the hardware tier names."""
    spec = load_yaml("spec.yaml")
    return {"registry": registry.load_registry(), "machines": machines(), "default_machine": spec.get("default_machine"),
            "this_machine": this_machine(),
            "plans": planmod.list_saved(), "levels": planmod.LEVELS, "serving": planmod.SERVING,
            "spec": {k: spec.get(k) for k in ("slo", "gpu", "billing", "quality_floors", "student_day")},
            "setup_jobs": {k: v[0] for k, v in jobs.SETUP_JOBS.items()}, "tiers": machine.TIERS}


@app.get("/api/machine")
def machine_info(fresh: bool = False, _: dict = user_dep):
    """GET /api/machine: the machine check for the Machine screen: GPUs, driver, disk, hardware
    tier and which first-run steps are done. `fresh=true` runs the check again now."""
    return {**machine_check(fresh), "busy": {str(k): v for k, v in jobs.runner.busy().items()}}


@app.put("/api/machines/{key}")
def set_machine(key: str, body: dict = Body(...), _: dict = run_dep):
    """PUT /api/machines/{key}: set a machine's label and $ per GPU-hour. A price set here
    overrides spec.yaml's entry. Returns all machine prices."""
    key = planmod.slug(key)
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
def unset_machine(key: str, _: dict = run_dep):
    """DELETE /api/machines/{key}: remove a price set in the app, so spec.yaml's entry
    (if any) shows again. Returns all machine prices."""
    db.execute("DELETE FROM machines WHERE key=?", (key,))     # spec.yaml's entry, if any, shows again
    return machines()


def _checked(body: dict) -> dict:
    """The validated plan from a request body ({"plan": ...} or the plan itself), with its machine
    set to this server. Raises PlanError when this server has no machine name or no price."""
    p = planmod.normalize(body.get("plan") or body)
    p["machine"] = this_machine()          # a plan's own `machine` only matters on the command line
    if not p["machine"]:
        raise planmod.PlanError("this server has no machine name: set BENCH_MACHINE, or default_machine in spec.yaml")
    if p["machine"] not in machines():
        raise planmod.PlanError(f"this server ({p['machine']}) has no price yet: add it on the Machine page")
    return p


@app.post("/api/plans/check")
def check_plan(body: dict = Body(...), _: dict = user_dep):
    """POST /api/plans/check: validate a plan without saving it. Returns the plan with defaults
    filled in, the estimated minutes and the GPUs it needs. Any signed-in user."""
    p = _checked(body)
    n = machine_check()["gpu_count"]
    return {"plan": p, "minutes": planmod.estimate_minutes(p), "gpus": planmod.gpus_needed(p, n)}


@app.post("/api/plans")
def save_plan(body: dict = Body(...), _: dict = run_dep):
    """POST /api/plans: validate a plan and save it under its name. Returns the file name and all
    saved plans. Needs the permission to start runs."""
    p = _checked(body)
    return {"file": planmod.save(p).stem, "plans": planmod.list_saved()}


@app.delete("/api/plans/{name}")
def delete_plan(name: str, _: dict = run_dep):
    """DELETE /api/plans/{name}: delete a saved plan. Returns the saved plans that remain.
    Needs the permission to start runs."""
    f = planmod.plan_path(name)
    if f.exists():
        f.unlink()
    return {"plans": planmod.list_saved()}


# ---------------------------------------------------------------- runs

def _run_or_404(rid: str) -> dict:
    """The run with this id from the run index, or a 404 error."""
    r = jobs.runner.get(rid)
    if not r:
        raise HTTPException(404, "No such run.")
    r["baseline_group"] = baseline_group(r)
    return r


def baseline_group(r: dict) -> dict:
    """Baselines are kept per model per machine: the run's tutor LLM(s) (or, without one,
    its other models) on its machine. Demo-engine runs form their own groups."""
    cells = (r.get("plan") or {}).get("cells") or {}
    models = sorted(set(planmod.llm_models({"cells": cells}))) or sorted({m for ms in cells.values() for m in ms})
    machine_key = r.get("machine") or "unknown machine"
    demo = r.get("engine") == "demo"
    label = f"{' + '.join(models) or 'unknown models'} on {machine_key}{' (demo)' if demo else ''}"
    return {"key": label, "label": label, "machine": machine_key, "models": models, "demo": demo}


def _baselines() -> dict:
    """Baseline group key -> its baseline run."""
    out = {}
    for b in db.query("SELECT * FROM runs WHERE kind='benchmark' AND is_baseline=1 AND summary IS NOT NULL"):
        b = db.decode_run_row(b)
        out[baseline_group(b)["key"]] = b
    return out


@app.post("/api/runs")
def start_run(body: dict = Body(...), user: dict = run_dep):
    """POST /api/runs: validate a plan and queue it as a benchmark run on this server. Returns the
    queued run. Needs the permission to start runs."""
    return jobs.runner.submit(_checked(body), user["email"])


@app.post("/api/setup/{job}")
def start_setup(job: str, user: dict = run_dep):
    """POST /api/setup/{job}: queue one of the first-run setup jobs (a key of jobs.SETUP_JOBS).
    Returns the queued run. Needs the permission to start runs."""
    if job not in jobs.SETUP_JOBS:
        raise HTTPException(404, "No such setup step.")
    _machine_cache["t"] = 0
    return jobs.runner.submit_setup(job, user["email"])


@app.get("/api/runs")
def list_runs(kind: str = "benchmark", _: dict = user_dep):
    """GET /api/runs: the benchmark runs in the index, newest first, each with its summary."""
    jobs.sync_index()
    rows = [db.decode_run_row(r) for r in db.query("SELECT * FROM runs WHERE kind=? ORDER BY created DESC, id DESC LIMIT 500", (kind,))]
    baselines = _baselines()
    for r in rows:
        r["baseline_group"] = baseline_group(r) if kind == "benchmark" else None
        r.pop("plan", None) if kind == "setup" else None
        s, b = r.get("summary") or {}, baselines.get((r["baseline_group"] or {}).get("key"))
        r["vs_baseline"] = None
        if b and b["id"] != r["id"] and s.get("total_usd_month_at_util") and b["summary"].get("total_usd_month_at_util"):
            r["vs_baseline"] = {"baseline": b["id"],
                                "delta": s["total_usd_month_at_util"] / b["summary"]["total_usd_month_at_util"] - 1}
        if r["status"] == "running":
            pr = jobs.runner.progress(r)
            r["progress"] = {k: pr[k] for k in ("done", "total", "current")}
        if r["status"] in jobs.ACTIVE:
            r["cancelling"] = r["id"] in jobs.runner.cancelled
    return {"runs": rows}


@app.get("/api/runs/{rid}")
def get_run(rid: str, _: dict = user_dep):
    """GET /api/runs/{rid}: one run from the index, with its baseline group and live step progress.
    Any signed-in user."""
    r = _run_or_404(rid)
    r["progress"] = jobs.runner.progress(r)
    return r


@app.get("/api/runs/{rid}/log")
def run_log(rid: str, offset: int = 0, name: str = "job.log", _: dict = user_dep):
    """GET /api/runs/{rid}/log: a chunk of one of the run's .log files (job.log unless `name` says
    otherwise) from `offset`, for the live log view. Returns the text, the next offset and the
    file size. Any signed-in user."""
    r = _run_or_404(rid)
    if "/" in name or "\\" in name or not name.endswith(".log"):
        raise HTTPException(400, "Bad log name.")
    return jobs.read_log(Path(r["dir"]) / name, offset)


@app.post("/api/runs/{rid}/cancel")
def cancel_run(rid: str, _: dict = run_dep):
    """POST /api/runs/{rid}/cancel: cancel a queued or running run. Returns the run.
    Needs the permission to start runs."""
    _run_or_404(rid)
    return jobs.runner.cancel(rid)


@app.patch("/api/runs/{rid}")
def edit_run(rid: str, body: dict = Body(...), _: dict = run_dep):
    """PATCH /api/runs/{rid}: set a run's note, or make it the baseline of its group (replacing the
    group's previous baseline) or stop it being one. Returns the updated run.
    Needs the permission to start runs."""
    r = _run_or_404(rid)
    if "note" in body:
        db.execute("UPDATE runs SET note=? WHERE id=?", (str(body["note"] or "")[:500], rid))
    if "is_baseline" in body:
        if body["is_baseline"]:
            if not r.get("summary"):
                raise HTTPException(400, "Only a run with a finished report can be the baseline.")
            old = _baselines().get(r["baseline_group"]["key"])                      # one baseline per model per machine
            if old and old["id"] != rid:
                db.execute("UPDATE runs SET is_baseline=0 WHERE id=?", (old["id"],))
        db.execute("UPDATE runs SET is_baseline=? WHERE id=?", (int(bool(body["is_baseline"])), rid))
    return _run_or_404(rid)


def _strip_dataset_fields(d: dict, user: dict) -> dict:
    """Sample media and reference text come from research-only datasets; show them only with the permission."""
    for b in d["benchmarks"]:
        for s in b["samples"]:
            for key in ("audio", "page"):
                if s.get(key):
                    p = Path(s[key])
                    ok = user["can_view_datasets"] and datasets._inside(p) and p.exists()
                    s[key] = datasets.relative_path(p.resolve()) if ok else None
                    s[key + "_name"] = p.name
            if not user["can_view_datasets"] and "reference" in s:
                s["reference"] = None
                s["hidden"] = True
    return d


@app.get("/api/runs/{rid}/detail")
def run_detail(rid: str, user: dict = user_dep):
    """GET /api/runs/{rid}/detail: what the Results screen shows for one run: its summary,
    cost lines, per-unit costs, latency tables and notes."""
    r = _run_or_404(rid)
    d = _strip_dataset_fields(results.detail(Path(r["dir"])), user)
    d["row"] = r
    b = _baselines().get(r["baseline_group"]["key"])
    b = b if b and b["id"] != rid else None
    d["baseline"] = {"id": b["id"], "group": r["baseline_group"]["label"],
                     "total_usd_month_at_util": (b["summary"] or {}).get("total_usd_month_at_util")} if b else None
    return d


@app.get("/api/runs/{rid}/report")
def run_report(rid: str, _: dict = user_dep):
    """GET /api/runs/{rid}/report: the run's self-contained HTML report (report.html)."""
    f = Path(_run_or_404(rid)["dir"]) / "report.html"
    if not f.exists():
        raise HTTPException(404, "This run has no report.")
    # The report is self-contained HTML with inline scripts; sandbox it away from the app's origin.
    return HTMLResponse(f.read_text(encoding="utf-8"), headers={"Content-Security-Policy": "sandbox allow-scripts"})


@app.get("/api/compare")
def compare(a: str, b: str, _: dict = user_dep):
    """GET /api/compare?a=...&b=...: two runs side by side (a is the 'before'): the change in cost,
    speed and quality, with a warning when they are in different baseline groups. Any signed-in user."""
    ra, rb = _run_or_404(a), _run_or_404(b)
    out = results.compare(Path(ra["dir"]), Path(rb["dir"]))
    out["runs"] = {"a": {k: ra[k] for k in ("id", "name", "created", "machine", "mode", "note", "is_baseline", "baseline_group")},
                   "b": {k: rb[k] for k in ("id", "name", "created", "machine", "mode", "note", "is_baseline", "baseline_group")}}
    if "warnings" in out and ra["baseline_group"]["key"] != rb["baseline_group"]["key"]:
        out["warnings"].append(f"The runs are in different baseline groups ({ra['baseline_group']['label']} vs "
                               f"{rb['baseline_group']['label']}); baselines and the savings ledger are kept per model per machine.")
    return out


# ---------------------------------------------------------------- benchmark data

@app.get("/api/data")
def data(_: dict = data_dep):
    """GET /api/data: for each workload, its datasets, source and licence, record counts and
    sample records (the Benchmark data screen)."""
    return datasets.overview()


@app.get("/api/data/file")
def data_file(path: str, _: dict = data_dep):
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
