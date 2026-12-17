"""Baselines: one reference run per model per machine, and the rule for comparing a run's cost with it.
History, Results, Compare and the nightly check all use these rules. This module doesn't import the
web app, so the nightly run can use it without loading FastAPI."""
from __future__ import annotations

from . import db, plan as planmod, results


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


def coverage_note(summary: dict, base: dict, names: tuple[str, str] = ("this run", "the baseline")) -> str | None:
    """Why two reports' costs can't be compared, or None when they can. Their totals must leave
    out the same workloads (bench/cost_report.py lists them in `missing`). `names` are what the
    note calls the two runs."""
    ours, theirs = set(summary.get("missing") or []), set(base.get("missing") or [])
    if ours == theirs:
        return None
    parts = []
    if ours - theirs:
        parts.append(f"{names[0]} leaves out {', '.join(sorted(ours - theirs))}")
    if theirs - ours:
        parts.append(f"{names[1]} leaves out {', '.join(sorted(theirs - ours))}")
    return "The reports cover different workloads: " + " and ".join(parts) + "."


def cost_change(summary: dict | None, base: dict | None) -> dict:
    """The change in $ per student-month from the baseline's report (`base`) to this one:
    {"delta": fraction or None, "cheaper": True/False, or None when under results.NOISE (1%) apart,
    "note": why there is no delta}. Reports are compared only when they cover the same workloads
    and the baseline's total is above zero."""
    total = (summary or {}).get("total_usd_month_at_util")
    was = (base or {}).get("total_usd_month_at_util")
    if total is None or not was or was <= 0:
        return {"delta": None, "cheaper": None, "note": None}
    note = coverage_note(summary, base)
    if note:
        return {"delta": None, "cheaper": None, "note": note}
    delta = total / was - 1
    return {"delta": delta, "cheaper": None if abs(delta) < results.NOISE else delta < 0, "note": None}
