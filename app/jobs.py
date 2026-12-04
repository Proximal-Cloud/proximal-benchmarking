"""Run index: finds the run folders the benchmark scripts wrote (scripts/run_all.sh)
and lists them in SQLite, so the app can show their results."""
from __future__ import annotations

import json
import time

from . import config, db, results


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
