"""Job runner (roadmap 1.1): benchmark and setup jobs run as background processes,
one at a time per GPU, with a live log and cancel. A run another process starts on this
server (the nightly run) joins the same index, so it is listed, holds its GPUs and can be
cancelled like the app's own.

A job waits in the queue until every GPU it needs is free, and every model server it starts:
scripts/serve_llm.sh gives each model one service name and one port, so two jobs that serve
the same model can't overlap even on different GPUs. Launching a job and cancelling it are
each one database transaction, so they can't interleave. Each job runs in its own process
group, so cancel stops the benchmark and everything it started; the plan runner then shuts
down the model servers it started. Jobs survive an app restart: on start-up the runner
re-attaches to any job whose process is still alive."""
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

from bench.evidence.records import load_json

from . import config, db, machine, results
from . import plan as planmod

SETUP_JOBS = {
    "prep_machine": ("Install the Python environments", ["bash", "scripts/00_prep_machine.sh"]),
    "download_models": ("Download models and ShareGPT", ["bash", "scripts/01_download_models.sh"]),
    "setup_bodhan": ("Set up the ASR / TTS / OCR environments", ["bash", "scripts/02_setup_bodhan_envs.sh"]),
    "prep_inputs": ("Build the benchmark inputs from public datasets",
                    ["bash", "-c", '"$VENVS/tts/bin/python" -m bench.datasets.public --out "$INPUTS" --cache "$TF_HOME/dataset-cache"']),
}
ACTIVE = ("queued", "running")
KILL_AFTER_S = 90


class Busy(Exception):
    """Another run holds what a run needs, or is queued or running when the run needs the machine to itself."""

    def __init__(self, runs: list[str]):
        """`runs`: the ids of the runs in the way."""
        super().__init__(", ".join(runs))
        self.runs = runs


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
        a new run folder holding plan.yaml and add a queued row to the run index, with the GPUs and
        model servers it will hold. Returns that run. Raises PlanError when the GPUs aren't there."""
        need = gpus_for(plan)
        servers = planmod.servers_needed(plan)
        plan = with_saved_price(plan)
        stem = f"{plan.get('machine') or socket.gethostname().split('.')[0]}-{time.strftime('%Y%m%d-%H%M')}"
        rid, i = stem, 1
        while (config.RESULTS / rid).exists() or db.query_one("SELECT id FROM runs WHERE id=?", (rid,)):
            i += 1
            rid = f"{stem}-{i}"
        d = config.RESULTS / rid
        d.mkdir(parents=True)
        (d / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
        db.execute("INSERT INTO runs (id, kind, name, status, machine, mode, engine, plan, gpus, resources, dir, user, created, note) "
              "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (rid, "benchmark", plan["name"], "queued", plan.get("machine"), plan["mode"], plan["engine"], json.dumps(plan),
               json.dumps(need), json.dumps(servers), str(d), user, db.timestamp_now(), plan.get("note") or None))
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
        SIGTERM once (and SIGKILL from the loop if it is still alive after KILL_AFTER_S seconds).
        A run that has already ended is left as it is. The check is one transaction with no launch
        in between: a queued run cancelled here never starts, and a run that has just started is
        seen as running, with its pid, and stopped."""
        pid = None
        with db.transaction():
            r = db.query_one("SELECT * FROM runs WHERE id=?", (rid,))
            if r and r["status"] == "queued":
                db.execute("UPDATE runs SET status='cancelled', ended=? WHERE id=?", (db.timestamp_now(), rid))
            elif r and r["status"] == "running" and rid not in self.cancelled:
                self.cancelled[rid] = time.time()
                pid = r["pid"]
        if pid:
            self._signal(pid, signal.SIGTERM)
        return self.get(rid)

    @staticmethod
    def _signal(pid, sig):
        """Send a signal to a job's whole process group; does nothing if the group is gone or there is no pid."""
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError, TypeError):
            pass

    # ---------------------------------------------------------------- runs another process started

    def start_reserved(self, rid: str, plan: dict, d: Path, need: list[int], servers: list[str], launch,
                       user: str, source: str, when_idle: bool = True) -> subprocess.Popen:
        """Start a run that another process owns, such as the nightly run, and enter it in the index
        as running. One transaction checks that nothing else is queued or running (when_idle) and
        that its GPUs and model servers are free, calls `launch()` to start it, and records it with
        the pid. A run started from the app therefore can't take the same GPUs in between, and from
        then on the app lists the run, keeps its GPUs busy and can cancel it.

        `launch()` returns the Popen; start it with start_new_session=True so that its pid leads its
        process group, as for a job the app launches. Returns that Popen. Raises Busy with the runs
        in the way."""
        proc = None
        try:
            with db.transaction():
                if when_idle and active_runs():
                    raise Busy(active_runs())
                held = self.held(skip_gone=True)
                clash = sorted({held[x] for x in [*need, *servers] if x in held})
                if clash:
                    raise Busy(clash)
                proc = launch()
                now = db.timestamp_now()
                db.execute("INSERT INTO runs (id, kind, name, status, source, machine, mode, engine, plan, gpus, resources, dir, user, pid, "
                           "created, started, note) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (rid, "benchmark", plan["name"], "running", source, plan.get("machine"), plan["mode"], plan["engine"],
                            json.dumps(plan), json.dumps(need), json.dumps(servers), str(d), user, proc.pid, now, now, plan.get("note") or None))
        except BaseException:
            if proc is not None and proc.poll() is None:       # started, but not recorded: don't leave it running unlisted
                self._signal(proc.pid, signal.SIGKILL)
            raise
        return proc

    def close(self, rid: str, rc: int | None, wait_s: float = 3.0):
        """Record the end of a run started with start_reserved(), from the process that started it.
        A running web app notices the end within a second and records it itself (it knows whether
        Cancel was pressed), so give it `wait_s` seconds first; record it here only if nothing did."""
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
        whether a cancel is under way and, while queued, which GPUs and model servers it is waiting for."""
        r = db.decode_run_row(db.query_one("SELECT * FROM runs WHERE id=?", (rid,)))
        if r and r["status"] in ACTIVE:
            r["cancelling"] = rid in self.cancelled
            if r["status"] == "queued":
                held = self.held()
                r["waiting_for"] = sorted(str(g) for g in set(r["gpus"] or []) & set(held))
                r["waiting_for_servers"] = sorted(x.split(":", 1)[1] for x in set(r["resources"] or []) & set(held)
                                                  if x.startswith("service:"))
        return r

    def held(self, skip_gone: bool = False) -> dict:
        """What the running jobs hold, mapped to the run holding it: GPU indices, "setup",
        "service:<name>" and "port:<n>". skip_gone leaves out a run whose process no longer exists
        (the app stopped while it ran and hasn't recorded its end yet)."""
        out = {}
        for r in db.query("SELECT id, gpus, resources, pid FROM runs WHERE status='running'"):
            if skip_gone and process_gone(r["pid"]):
                continue
            for x in json.loads(r["gpus"] or "[]") + json.loads(r["resources"] or "[]"):
                out[x] = r["id"]
        return out

    def busy(self) -> dict:
        """GPU index (or 'setup') -> the run using it: the Machine page's "In use by" column."""
        return {k: v for k, v in self.held().items() if not (isinstance(k, str) and ":" in k)}

    def progress(self, r: dict) -> dict:
        """Live step progress from the run folder's run.json."""
        run = load_json(Path(r["dir"]) / "run.json") or {}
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
        whose GPUs and model servers are all free."""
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
        # rowid: the order the runs were queued in (ids made in the same minute end -2 ... -10, which don't sort as text)
        for r in db.query("SELECT id FROM runs WHERE status='queued' ORDER BY rowid"):
            self._launch(r["id"])

    def _launch(self, rid: str) -> bool:
        """Start one queued job if everything it holds (GPUs, model servers, ports) is free, in its own
        process group, with its output going to job.log in the run folder: the setup script, or
        `python -m app.plan_run` for a benchmark. Re-reading the row, the check, starting the process
        and marking it running with its pid are one transaction: a cancel waits for it and then sees
        the run as running, and a run cancelled before it never starts. Returns True when started."""
        proc = None
        try:
            with db.transaction():
                r = db.query_one("SELECT * FROM runs WHERE id=?", (rid,))
                if not r or r["status"] != "queued":
                    return False                                   # cancelled since the loop read the queue
                held = self.held(skip_gone=True)
                if any(x in held for x in json.loads(r["gpus"] or "[]") + json.loads(r["resources"] or "[]")):
                    return False
                d = Path(r["dir"])
                if r["kind"] == "setup":
                    cmd, env = SETUP_JOBS[r["name"]][1], config.script_env()
                    env.pop("HF_HUB_OFFLINE", None)
                else:
                    cmd = [sys.executable, "-m", "app.plan_run", str(d / "plan.yaml"), "--out", str(d)]
                    env = job_env(r["machine"])
                log = open(d / "job.log", "ab")
                try:
                    proc = subprocess.Popen(cmd, cwd=config.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, start_new_session=True)
                except Exception as e:
                    log.write(f"could not start: {e}\n".encode())
                    db.execute("UPDATE runs SET status='failed', ended=? WHERE id=?", (db.timestamp_now(), rid))
                    return False
                finally:
                    log.close()
                db.execute("UPDATE runs SET status='running', started=?, pid=? WHERE id=?", (db.timestamp_now(), proc.pid, rid))
        except BaseException:
            if proc is not None and proc.poll() is None:       # started, but not recorded: don't leave it running unlisted
                self._signal(proc.pid, signal.SIGKILL)
            raise
        self.procs[rid] = proc
        return True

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
        state = (load_json(d / "run.json") or {}).get("state")
        if was_cancelled or state == "cancelled":
            status = "cancelled"
        elif state in ("done", "partial", "failed"):
            status = state
        else:
            status = "failed"      # the process died without writing its final state
        index_run(rid, d, status)
        db.execute("UPDATE runs SET ended=?, pid=NULL WHERE id=?", (db.timestamp_now(), rid))


def gpus_for(plan: dict) -> list[int]:
    """The GPU indices a validated plan occupies on this machine (empty for the demo engine),
    including a second card when one can't hold the model (see plan.model_gpus).
    Raises PlanError when the machine doesn't have them."""
    n_gpus = len(machine.detect_gpus())
    if plan["engine"] != "demo" and n_gpus == 0:
        raise planmod.PlanError("No GPU is visible on this machine. Only the demo engine can run here.")
    need = planmod.gpus_needed(plan, n_gpus, machine.gpu_backend())
    if any(g >= max(1, n_gpus) for g in need):
        raise planmod.PlanError(f"The plan asks for GPU(s) {need}, but this machine has {n_gpus}.")
    return need


def with_saved_price(plan: dict) -> dict:
    """The plan with its machine's price from the Machine page, unless the plan sets its own.
    Runs from the app and the nightly run are priced the same way."""
    if plan.get("machine") and plan.get("usd_per_gpu_hour") is None:
        m = db.query_one("SELECT usd_per_gpu_hour FROM machines WHERE key=?", (plan["machine"],))
        if m and m["usd_per_gpu_hour"] is not None:
            return {**plan, "usd_per_gpu_hour": m["usd_per_gpu_hour"]}
    return plan


def job_env(machine_key: str | None) -> dict:
    """Environment for a benchmark job: the scripts' environment, plus the machine's label when one
    was set on the Machine page (the cost report shows it)."""
    env = config.script_env()
    m = db.query_one("SELECT label FROM machines WHERE key=?", (machine_key,)) if machine_key else None
    if m and m["label"]:
        env["TF_MACHINE_LABEL"] = m["label"]
    return env


def active_runs() -> list[str]:
    """Ids of the runs queued or running on this server, whoever started them. A running entry
    whose process no longer exists (the app was stopped while it ran) does not count."""
    rows = db.query("SELECT id, status, pid FROM runs WHERE status IN ('queued', 'running') ORDER BY created, id")
    return [r["id"] for r in rows if not (r["status"] == "running" and process_gone(r["pid"]))]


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
    run = load_json(d / "run.json") or {}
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
        run = load_json(d / "run.json") or {}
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
