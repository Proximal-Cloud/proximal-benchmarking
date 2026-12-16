"""Job runner (roadmap 1.1): benchmark and setup jobs run as background processes,
one at a time per GPU, with a live log and cancel. A run another process starts on this
server (the nightly run) joins the same index, so it is listed, holds its GPUs and can be
cancelled like the app's own.

A job waits in the queue until every GPU it needs is free. Each job runs in its
own process group, so cancel stops the benchmark and everything it started; the
plan runner then shuts the model servers down. Jobs survive an app restart: on
start-up the runner re-attaches to any job whose process is still alive."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

from . import config, db, machine, plan as planmod, results

SETUP_JOBS = {
    "prep_machine": ("Install the Python environments", ["bash", "scripts/00_prep_machine.sh"]),
    "download_models": ("Download models and ShareGPT", ["bash", "scripts/01_download_models.sh"]),
    "setup_bodhan": ("Set up the ASR / TTS / OCR environments", ["bash", "scripts/02_setup_bodhan_envs.sh"]),
    "prep_inputs": ("Build the benchmark inputs from public datasets",
                    ["bash", "-c", '"$VENVS/tts/bin/python" bench/prep_public_inputs.py --out "$INPUTS" --cache "$TF_HOME/dataset-cache"']),
}
ACTIVE = ("queued", "running")
KILL_AFTER_S = 90


class JobRunner:
    def __init__(self):
        """Start empty: no processes, no cancel requests, and the background loop not yet started."""
        self.procs: dict[str, subprocess.Popen] = {}
        self.cancelled: dict[str, float] = {}      # run id -> when cancel was asked
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- submit / cancel

    def submit(self, plan: dict, user: str) -> dict:
        """Queue a benchmark run for a validated plan: check the machine has the GPUs it asks for, make
        a new run folder holding plan.yaml and add a queued row to the run index. Returns that run.
        Raises PlanError when the GPUs aren't there."""
        need = gpus_for(plan)
        m = db.query_one("SELECT * FROM machines WHERE key=?", (plan.get("machine"),)) if plan.get("machine") else None
        if m and "usd_per_gpu_hour" not in plan:
            plan = {**plan, "usd_per_gpu_hour": m["usd_per_gpu_hour"]}     # the price set in the UI
        stem = f"{plan.get('machine') or socket.gethostname().split('.')[0]}-{time.strftime('%Y%m%d-%H%M')}"
        rid, i = stem, 1
        while (config.RESULTS / rid).exists() or db.query_one("SELECT id FROM runs WHERE id=?", (rid,)):
            i += 1
            rid = f"{stem}-{i}"
        d = config.RESULTS / rid
        d.mkdir(parents=True)
        (d / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
        db.execute("INSERT INTO runs (id, kind, name, status, machine, mode, engine, plan, gpus, dir, user, created, note) "
              "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (rid, "benchmark", plan["name"], "queued", plan.get("machine"), plan["mode"], plan["engine"], json.dumps(plan),
               json.dumps(need), str(d), user, db.timestamp_now(), plan.get("note") or None))
        return self.get(rid)

    def submit_setup(self, job: str, user: str) -> dict:
        """Queue one of the first-run setup jobs (a key of SETUP_JOBS) and return its run.
        Raises PlanError when the same job is already queued or running."""
        label, _ = SETUP_JOBS[job]
        if db.query_one("SELECT id FROM runs WHERE kind='setup' AND name=? AND status IN ('queued','running')", (job,)):
            raise planmod.PlanError(f"'{label}' is already running.")
        rid = f"setup-{job}-{time.strftime('%Y%m%d-%H%M%S')}"
        d = config.RESULTS / "_setup" / rid
        d.mkdir(parents=True)
        db.execute("INSERT INTO runs (id, kind, name, status, gpus, dir, user, created, note) VALUES (?,?,?,?,?,?,?,?,?)",
              (rid, "setup", job, "queued", json.dumps(["setup"]), str(d), user, db.timestamp_now(), label))
        return self.get(rid)

    def cancel(self, rid: str) -> dict:
        """Cancel a run and return it. A queued run is marked cancelled at once; a running one gets
        SIGTERM (and SIGKILL from the loop if it is still alive after KILL_AFTER_S seconds).
        A run that has already ended is left as it is."""
        r = db.query_one("SELECT * FROM runs WHERE id=?", (rid,))
        if not r or r["status"] not in ACTIVE:
            return self.get(rid)
        if r["status"] == "queued":
            db.execute("UPDATE runs SET status='cancelled', ended=? WHERE id=? AND status='queued'", (db.timestamp_now(), rid))
        else:
            self.cancelled.setdefault(rid, time.time())
            self._signal(r["pid"], signal.SIGTERM)
        return self.get(rid)

    @staticmethod
    def _signal(pid, sig):
        """Send a signal to a job's whole process group; does nothing if the group is gone or there is no pid."""
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError, TypeError):
            pass

    # ---------------------------------------------------------------- runs another process started

    def adopt(self, rid: str, plan: dict, d: Path, need: list[int], pid: int, user: str, source: str) -> dict:
        """Add a run that another process has just started (the nightly run) to the index as running.
        The app then treats it like its own: it is listed as active, its GPUs count as busy so a
        new run waits in the queue, and Cancel stops it. `pid` must lead the run's process group
        (start it with start_new_session=True), as for a job the app launches. Returns the run."""
        now = db.timestamp_now()
        db.execute("INSERT INTO runs (id, kind, name, status, source, machine, mode, engine, plan, gpus, dir, user, pid, created, started, note) "
                   "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (rid, "benchmark", plan["name"], "running", source, plan.get("machine"), plan["mode"], plan["engine"], json.dumps(plan),
                    json.dumps(need), str(d), user, pid, now, now, plan.get("note") or None))
        return self.get(rid)

    def close(self, rid: str, rc: int | None, wait_s: float = 3.0):
        """Record the end of an adopted run, from the process that started it. A running web app
        notices the end within a second and records it itself (it knows whether Cancel was
        pressed), so give it `wait_s` seconds first; record it here only if nothing did."""
        deadline = time.time() + wait_s
        while True:
            r = db.query_one("SELECT status FROM runs WHERE id=?", (rid,))
            if not r or r["status"] not in ACTIVE:
                return
            if time.time() >= deadline:
                break
            time.sleep(0.2)
        self._finish(rid, rc)

    # ---------------------------------------------------------------- queries

    def get(self, rid: str) -> dict | None:
        """The run with this id from the run index, or None. A queued or running run also says
        whether a cancel is under way and, while queued, which GPUs it is waiting for."""
        r = db.decode_run_row(db.query_one("SELECT * FROM runs WHERE id=?", (rid,)))
        if r and r["status"] in ACTIVE:
            r["cancelling"] = rid in self.cancelled
            if r["status"] == "queued":
                busy = self.busy()
                r["waiting_for"] = sorted(str(g) for g in set(r["gpus"] or []) & set(busy))
        return r

    def busy(self) -> dict:
        """Resource (GPU index, or 'setup') -> the run holding it."""
        out = {}
        for r in db.query("SELECT id, gpus FROM runs WHERE status='running'"):
            for g in json.loads(r["gpus"] or "[]"):
                out[g] = r["id"]
        return out

    def progress(self, r: dict) -> dict:
        """Live step progress from the run folder's run.json."""
        run = results.load_json(Path(r["dir"]) / "run.json") or {}
        steps = run.get("steps") or []
        done = sum(1 for s in steps if s["state"] in ("done", "failed", "skipped"))
        return {"steps": steps, "done": done, "total": len(steps),
                "current": next((s["label"] for s in steps if s["state"] == "running"), None)}

    # ---------------------------------------------------------------- the loop

    def start(self):
        """App start-up: close off the jobs whose process died while the app was down, then
        start the background loop thread."""
        for r in db.query("SELECT id, pid FROM runs WHERE status='running'"):     # jobs from before a restart
            if not self._alive(r["pid"]):
                self._finish(r["id"], None)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="job-runner")
        self._thread.start()

    def shutdown(self):
        """Ask the background loop to stop. Jobs that are running are left running."""
        self._stop.set()

    @staticmethod
    def _alive(pid) -> bool:
        """True when a process with this pid exists and can be signalled by the app."""
        if not pid:
            return False
        try:
            os.kill(pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def _loop(self):
        """The background thread: one _tick() a second until shutdown. An error in a tick is
        printed and the loop goes on."""
        while not self._stop.is_set():
            try:
                self._tick()
            except Exception as e:   # keep the runner alive whatever one job does
                print(f"[jobs] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            self._stop.wait(1.0)

    def _tick(self):
        """One pass of the loop: finish the running jobs whose process has ended, kill the ones
        cancelled more than KILL_AFTER_S seconds ago, then launch the queued jobs, oldest first,
        whose GPUs are all free."""
        for r in db.query("SELECT id, pid FROM runs WHERE status='running'"):
            proc = self.procs.get(r["id"])
            if proc is not None:
                rc = proc.poll()
                if rc is not None:
                    self.procs.pop(r["id"], None)
                    self._finish(r["id"], rc)
                    continue
            elif not self._alive(r["pid"]):
                self._finish(r["id"], None)
                continue
            asked = self.cancelled.get(r["id"])
            if asked and time.time() - asked > KILL_AFTER_S:
                self._signal(r["pid"], signal.SIGKILL)
        busy = self.busy()
        for r in db.query("SELECT * FROM runs WHERE status='queued' ORDER BY created, id"):
            need = json.loads(r["gpus"] or "[]")
            if any(g in busy for g in need):
                continue
            self._launch(r)
            for g in need:
                busy[g] = r["id"]

    def _launch(self, r: dict):
        """Start a queued job in its own process group, with its output going to job.log in the run
        folder: the setup script, or `python -m app.plan_run` for a benchmark. The run is marked
        running with its pid, or failed if the process can't be started."""
        d = Path(r["dir"])
        env = config.script_env()
        if r["kind"] == "setup":
            cmd = SETUP_JOBS[r["name"]][1]
            env.pop("HF_HUB_OFFLINE", None)
        else:
            cmd = [sys.executable, "-m", "app.plan_run", str(d / "plan.yaml"), "--out", str(d)]
            m = db.query_one("SELECT label FROM machines WHERE key=?", (r["machine"],)) if r["machine"] else None
            if m and m["label"]:
                env["TF_MACHINE_LABEL"] = m["label"]
        log = open(d / "job.log", "ab")
        try:
            proc = subprocess.Popen(cmd, cwd=config.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        except Exception as e:
            log.write(f"could not start: {e}\n".encode())
            db.execute("UPDATE runs SET status='failed', ended=? WHERE id=?", (db.timestamp_now(), r["id"]))
            return
        finally:
            log.close()
        self.procs[r["id"]] = proc
        db.execute("UPDATE runs SET status='running', started=?, pid=? WHERE id=?", (db.timestamp_now(), proc.pid, r["id"]))

    def _finish(self, rid: str, rc: int | None):
        """Record that a job's process has ended (`rc` is its exit code, None when unknown). A setup
        job's status comes from the exit code; a benchmark's from the state in its run.json (failed
        when there is none), and its summary is stored in the index."""
        r = db.query_one("SELECT * FROM runs WHERE id=?", (rid,))
        d = Path(r["dir"])
        was_cancelled = self.cancelled.pop(rid, None) is not None
        if r["kind"] == "setup":
            status = "cancelled" if was_cancelled else ("done" if rc == 0 else "failed")
            db.execute("UPDATE runs SET status=?, ended=?, pid=NULL WHERE id=?", (status, db.timestamp_now(), rid))
            return
        state = (results.load_json(d / "run.json") or {}).get("state")
        if was_cancelled or state == "cancelled":
            status = "cancelled"
        elif state in ("done", "partial", "failed"):
            status = state
        else:
            status = "failed"      # the process died without writing its final state
        index_run(rid, d, status)
        db.execute("UPDATE runs SET ended=?, pid=NULL WHERE id=?", (db.timestamp_now(), rid))


def gpus_for(plan: dict) -> list[int]:
    """The GPU indices a validated plan occupies on this machine (empty for the demo engine).
    Raises PlanError when the machine doesn't have them."""
    n_gpus = len(machine.detect_gpus())
    need = planmod.gpus_needed(plan, n_gpus)
    if plan["engine"] != "demo" and n_gpus == 0:
        raise planmod.PlanError("No NVIDIA GPU is visible on this machine. Only the demo engine can run here.")
    if any(g >= max(1, n_gpus) for g in need):
        raise planmod.PlanError(f"The plan asks for GPU(s) {need}, but this machine has {n_gpus}.")
    return need


def process_gone(pid) -> bool:
    """True only when no process has this pid. A process owned by another user still exists."""
    if not pid:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def index_run(rid: str, d: Path, status: str | None = None):
    """Store a run folder's summary in the index (after a job ends, or for a folder made on the command line)."""
    s = results.summary(d)
    run = results.load_json(d / "run.json") or {}
    sets, args = ["summary=?", "tier=?"], [json.dumps(s) if s else None, (run.get("setup") or {}).get("tier")]
    if status:
        sets.append("status=?")
        args.append(status)
    db.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id=?", (*args, rid))


def sync_index():
    """Add run folders the index doesn't know yet (made by scripts/run_all.sh or `python -m app.plan_run`)."""
    if not config.RESULTS.exists():
        return
    known = {r["id"] for r in db.query("SELECT id FROM runs")}
    for d in sorted(config.RESULTS.iterdir()):
        if not d.is_dir() or d.name in known or d.name.startswith("_") or not (d / "report.json").exists():
            continue
        run = results.load_json(d / "run.json") or {}
        if run.get("state") == "running":
            continue                      # a command-line run still in progress
        plan = run.get("plan") or {}
        s = results.summary(d) or {}
        created = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime((d / "report.json").stat().st_mtime))
        insert_run_query = (
            "INSERT OR IGNORE INTO runs "
            "(id, kind, name, status, source, machine, tier, mode, engine, plan, dir, created, started, ended, summary) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        run_values = (
            d.name, "benchmark", plan.get("name") or "command line", run.get("state") or "done", "cli",
            plan.get("machine") or s.get("machine"), (run.get("setup") or {}).get("tier"), plan.get("mode"), plan.get("engine"),
            json.dumps(plan) if plan else None, str(d), run.get("started") or created, run.get("started"), run.get("ended") or created,
            json.dumps(s),
        )
        db.execute(insert_run_query, run_values)


def read_log(path: Path, offset: int, limit: int = 200_000) -> dict:
    """A chunk of a log file from `offset`, for the live log view."""
    if not path.exists():
        return {"text": "", "offset": 0, "size": 0}
    size = path.stat().st_size
    if offset < 0 or offset > size:
        offset = max(0, size - limit)
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(limit)
    return {"text": data.decode("utf-8", "replace"), "offset": offset + len(data), "size": size}


runner = JobRunner()
