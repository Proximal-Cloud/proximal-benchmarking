"""Shared comparison policy for web pages, CLI history and nightly alerts."""
NOISE = 0.01


def coverage_note(summary: dict, base: dict, names: tuple[str, str] = ("this run", "the baseline")) -> str | None:
    """Why two reports' costs can't be compared, or None when they can. Their totals must leave
    out the same workloads (bench/reporting/cost.py lists them in `missing`). `names` are what the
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
    {"delta": fraction or None, "cheaper": True/False, or None when under NOISE (1%) apart,
    "note": why there is no delta}. Reports are compared only when they cover the same workloads
    and the baseline's total is above zero."""
    empty = {"delta": None, "cheaper": None, "note": None}
    if not summary or not base:
        return empty
    note = coverage_note(summary, base)
    if note:
        return {**empty, "note": note}
    for key in ("demo", "machine", "profiles", "policy", "volumes", "protocols", "quality_basis"):
        if summary.get(key) != base.get(key):
            return {**empty, "note": f"Different {key.replace('_', ' ')}. Review the recorded settings."}
    if summary.get("below_floor") or base.get("below_floor"):
        return {**empty, "note": "A run missed a quality floor."}
    if summary.get("protocols") is not None:
        if not summary["protocols"] or None in summary["protocols"].values():
            return {**empty, "note": "Missing workload identity."}
        total, was = summary.get("gpu_seconds_per_day"), base.get("gpu_seconds_per_day")
        if total is None or not was or was <= 0:
            return empty
        price = base.get("usd_per_gpu_hour")
        util = base.get("utilization")
        if not price or not util or not base.get("days_per_month"):
            return {**empty, "note": "No positive common price basis."}
        multiplier = price * base["days_per_month"] / 3600
        empty.update(month=total*multiplier/util, baseline_month=was*multiplier/util,
                     pure=total*multiplier, baseline_pure=was*multiplier)
    else:
        if "profiles" in summary or "profiles" in base:
            return {**empty, "note": "Legacy report lacks a recorded protocol."}
        total, was = summary.get("total_usd_month_at_util"), base.get("total_usd_month_at_util")
        if total is None or not was or was <= 0:
            return empty
    delta = total / was - 1
    return {**empty, "delta": delta, "cheaper": None if abs(delta) < NOISE else delta < 0, "note": None}
