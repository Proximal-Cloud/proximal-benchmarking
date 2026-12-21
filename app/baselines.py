"""Baselines: one reference run per model per machine, and the rule for comparing a run's cost with it.
History, Results, Compare and the nightly check all use these rules. This module doesn't import the
web app, so the nightly run can use it without loading FastAPI."""
from __future__ import annotations

from . import db, plan as planmod
from .comparison import cost_change as cost_change


def group(r: dict) -> dict:
    """Baselines are kept per model per machine: the run's tutor LLM(s) (or, without one,
    its other models) on its machine. Demo-engine runs form their own groups."""
    cells = (r.get("plan") or {}).get("cells") or {}
    models = sorted(set(planmod.llm_models({"cells": cells}))) or sorted({m for ms in cells.values() for m in ms})
    machine_key = r.get("machine") or "unknown machine"
    demo = r.get("engine") == "demo"
    label = f"{' + '.join(models) or 'unknown models'} on {machine_key}{' (demo)' if demo else ''}"
    return {"key": label, "label": label, "machine": machine_key, "models": models, "demo": demo}


def all_baselines() -> dict:
    """Baseline group key -> its baseline run."""
    out = {}
    for b in db.query("SELECT * FROM runs WHERE kind='benchmark' AND is_baseline=1 AND summary IS NOT NULL"):
        b = db.decode_run_row(b)
        out[group(b)["key"]] = b
    return out


def baseline_for(r: dict) -> dict | None:
    """The baseline run of this run's group; None when there is none or the run is the baseline itself."""
    b = all_baselines().get(group(r)["key"])
    return b if b and b["id"] != r.get("id") else None


def set_baseline(rid: str, on: bool):
    """Make a run the baseline of its group, replacing the group's previous one, or stop it being one.
    One transaction, so two requests at the same moment can't leave a group with two baselines."""
    with db.transaction():
        if on:
            key = group(db.decode_run_row(db.query_one("SELECT * FROM runs WHERE id=?", (rid,))))["key"]
            for b in db.query("SELECT * FROM runs WHERE kind='benchmark' AND is_baseline=1 AND id<>?", (rid,)):
                if group(db.decode_run_row(b))["key"] == key:
                    db.execute("UPDATE runs SET is_baseline=0 WHERE id=?", (b["id"],))
        db.execute("UPDATE runs SET is_baseline=? WHERE id=?", (int(bool(on)), rid))
