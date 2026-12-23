"""Nightly benchmark run with alerts.

Runs one plan the same way the Run page does, then checks the result and sends one
message to the team's alert channel when something needs attention:

  - the run failed, was cut short, or produced no cost report
  - a tutor line had no load level that met its targets ("no qualified measurement")
  - a line missed its latency target
  - a quality number is on the wrong side of its floor (config/spec.yaml, quality_floors)
  - the cost per student-month rose against the baseline by more than
    `nightly.max_cost_increase` (config/spec.yaml); compared only when both reports
    cover the same workloads, as on the History and Results pages

It is priced like a run started from the web app: as this server's machine
(BENCH_MACHINE, or spec.yaml), at the price saved on the Machine page.

    python -m app.nightly                      # runs the plan named in spec.yaml (plans/nightly.yaml)
    python -m app.nightly plans/quick.yaml     # another plan
    python -m app.nightly --always-notify      # also send a message when all is well

The alert channel is an incoming webhook (Slack, Teams and Google Chat all accept this
format). Its address is a secret: set it in the environment as BENCH_ALERT_WEBHOOK,
never in a file in this repo. Without it the message is only printed.

While it runs, the run is in the web app's index like any other: the Run and History pages
list it as active, a run started from the app waits for the GPUs and model servers it holds,
and Cancel in the app stops it. For that, run this as the same OS user as the web app.

Schedule it with cron through scripts/nightly.sh (see the README).
Exit code: 0 nothing to report, 1 an alert was raised, 2 the run could not start.
"""
import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from math import isclose
from pathlib import Path

import yaml

from bench.evidence.records import load_json

from . import baselines, config, jobs, machine, results
from . import plan as planmod

DEFAULT_PLAN = "plans/nightly.yaml"
DEFAULT_MAX_COST_INCREASE = 0.10


def settings() -> dict:
    """The `nightly:` section of config/spec.yaml with defaults filled in."""
    raw = results.spec_now().get("nightly") or {}
    return {"plan": raw.get("plan") or DEFAULT_PLAN,
            "max_cost_increase": float(raw.get("max_cost_increase", DEFAULT_MAX_COST_INCREASE))}


def run_plan(out: Path, plan: dict, need: list[int], machine_key: str | None) -> int:
    """Run the plan in `out` and wait for it; returns its exit code. Checking that nothing else is
    queued or running, starting the run in its own process group and entering it in the web app's
    index as running are one step (jobs.JobRunner.start_reserved), so a run submitted from the app
    at the same moment waits for this one's GPUs and model servers; the app lists the run and can
    cancel it. If this command itself is interrupted, the run is stopped too.
    Raises jobs.Busy, before starting anything, when another run is queued or running."""
    cmd = [sys.executable, "-m", "app.plan_run", str(out / "plan.yaml"), "--out", str(out)]
    if machine_key:
        cmd += ["--machine", machine_key]
    started: dict = {}

    def launch() -> subprocess.Popen:
        """Start the plan runner in its own process group, writing to the run's job.log."""
        with open(out / "job.log", "ab") as log:
            return subprocess.Popen(cmd, cwd=config.ROOT, env=jobs.job_env(machine_key), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)

    def stop_run(_signum, _frame):
        """Signal handler: this command was interrupted, so stop the run it started, or don't start it."""
        proc = started.get("proc")
        if proc is None:
            raise KeyboardInterrupt
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

    handlers = {sig: signal.signal(sig, stop_run) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        started["proc"] = jobs.runner.start_reserved(out.name, plan, out, need, planmod.servers_needed(plan), launch,
                                                     user="nightly", source="nightly")
        rc = started["proc"].wait()
    except BaseException:           # never leave a run behind that nothing lists
        if started.get("proc"):
            stop_run(None, None)
            started["proc"].wait()
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    jobs.runner.close(out.name, rc)
    return rc


def baseline_for(plan: dict, machine_key: str | None) -> dict | None:
    """The baseline run this plan is compared with: the one for the same tutor model(s) on the same machine."""
    return baselines.baseline_for({"plan": plan, "machine": machine_key, "engine": plan.get("engine")})


def find_problems(state: str | None, summary: dict | None, baseline: dict | None, max_cost_increase: float) -> list[str]:
    """What needs attention in a finished nightly run, as short sentences. Empty when all is well."""
    problems = []
    if state != "done":
        problems.append(f"The run ended as '{state or 'unknown'}', not 'done'.")
    if not summary:
        problems.append("There is no cost report.")
        return problems
    for row in summary.get("lines") or []:
        if row.get("measured") == "no qualified measurement":       # bench/reporting/cost.py: no load level met its targets
            problems.append(f"{row['line']} had no qualified measurement: no load level met its targets.")
    if summary.get("slo_missed"):
        problems.append("Missed latency target: " + ", ".join(summary["slo_missed"]) + ".")
    if summary.get("below_floor"):
        problems.append("Below the quality floor: " + ", ".join(summary["below_floor"]) + ".")
    previous = (baseline or {}).get("summary") or {}
    change = baselines.cost_change(summary, previous)        # the History and Results pages' rule
    if change["note"]:
        problems.append(f"Cost not compared with the baseline {baseline['id']}: {change['note']}")
    elif change["delta"] is not None and rises_above(change["delta"], max_cost_increase):
        problems.append(f"Cost per student-month at baseline prices is ${change.get('month', summary['total_usd_month_at_util']):.2f}, up {change['delta']:.0%} on the "
                        f"baseline {baseline['id']} (${previous['total_usd_month_at_util']:.2f}); the alert level is "
                        f"{max_cost_increase:.0%}.")
    return problems


def rises_above(change: float, limit: float) -> bool:
    """True when a cost change is above the alert level. A change equal to it, give or take
    floating-point rounding (110 against 100 is 0.10000000000000009), is not."""
    return change > limit and not isclose(change, limit, abs_tol=1e-12)


def message(run_id: str, plan_name: str, problems: list[str], summary: dict | None, baseline: dict | None) -> str:
    """The text sent to the alert channel."""
    host = socket.gethostname().split(".")[0]
    head = f"Nightly benchmark {run_id} (plan {plan_name}) on {host}: "
    total = (summary or {}).get("total_usd_month_at_util")
    cost = f" Cost per student-month: ${total:.2f}." if total is not None else ""
    if not problems:
        note = "" if baseline else " No baseline is set for this model and machine, so cost was not compared."
        return head + "all checks passed." + cost + note
    return head + f"{len(problems)} thing(s) need attention.\n" + "\n".join(f"- {p}" for p in problems) + ("\n" + cost.strip() if cost else "")


def notify(text: str) -> bool:
    """Post the message to the alert channel. False when no channel is set or the post failed."""
    url = os.environ.get("BENCH_ALERT_WEBHOOK", "").strip()
    if not url:
        print("   no alert channel set (BENCH_ALERT_WEBHOOK): the message was only printed", flush=True)
        return False
    req = urllib.request.Request(url, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            ok = 200 <= resp.status < 300
    except (urllib.error.URLError, OSError) as e:
        print(f"   the alert could not be sent: {type(e).__name__}", flush=True)      # never print the address
        return False
    print("   alert sent" if ok else "   the alert channel refused the message", flush=True)
    return ok


def skipped(busy: list[str]) -> int:
    """Report that the nightly run was skipped because other runs are in progress; returns exit code 2."""
    text = (f"Nightly benchmark on {socket.gethostname().split('.')[0]} was skipped: "
            f"another run is in progress ({', '.join(busy)}).")
    print(text, flush=True)
    notify(text)
    return 2


def main(argv=None) -> int:
    """Run the nightly plan, check the result and raise an alert if needed."""
    conf = settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", nargs="?", default=conf["plan"], help=f"run plan YAML (default {conf['plan']})")
    ap.add_argument("--always-notify", action="store_true", help="send a message even when every check passed")
    a = ap.parse_args(argv)

    plan_file = Path(a.plan) if Path(a.plan).is_absolute() else config.ROOT / a.plan
    try:
        plan = planmod.normalize(yaml.safe_load(plan_file.read_text(encoding="utf-8")))
    except (OSError, planmod.PlanError, yaml.YAMLError) as e:
        text = f"Nightly benchmark on {socket.gethostname().split('.')[0]} could not start: plan {a.plan}: {e}"
        print(text, flush=True)
        notify(text)
        return 2
    busy = jobs.active_runs()
    if busy:
        return skipped(busy)
    try:
        need = jobs.gpus_for(plan)
    except planmod.PlanError as e:
        text = f"Nightly benchmark on {socket.gethostname().split('.')[0]} could not start: {e}"
        print(text, flush=True)
        notify(text)
        return 2

    # Like a run from the web app: priced as this server, at the price saved on the Machine page.
    machine_key = machine.this_machine(results.spec_now()) or plan.get("machine")
    stem = f"{machine_key or socket.gethostname().split('.')[0]}-{time.strftime('%Y%m%d-%H%M')}-nightly"
    out, i = config.RESULTS / stem, 1
    while out.exists():
        i += 1
        out = config.RESULTS / f"{stem}-{i}"
    out.mkdir(parents=True)
    plan = jobs.with_saved_price({**plan, "note": plan.get("note") or "nightly run",
                                  **({"machine": machine_key} if machine_key else {})})
    (out / "plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    print(f"== nightly run {out.name}", flush=True)
    try:
        run_plan(out, plan, need, machine_key)
    except jobs.Busy as e:              # a run started from the app between the check above and now
        shutil.rmtree(out, ignore_errors=True)
        return skipped(e.runs)

    state = (load_json(out / "run.json") or {}).get("state")
    summary = results.summary(out)
    baseline = baseline_for(plan, machine_key)
    problems = find_problems(state, summary, baseline, conf["max_cost_increase"])
    text = message(out.name, plan["name"], problems, summary, baseline)
    print(text, flush=True)
    if problems or a.always_notify:
        notify(text)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
