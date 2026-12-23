"""Derive comparable operating points without changing saved measurements."""
from bench.evidence.records import digest
from bench.workloads.llm.scoring import rescore

SCORER_VERSION = 2


def tutor_volumes(result, spec):
    """Daily token counts for this session profile, with the spec as the default."""
    profile = (result or {}).get("profile") or {}
    return {**spec["student_day"]["llm"], **(profile.get("student_day") or {})}


def tutor_gpu_seconds(result, level, spec):
    output = tutor_volumes(result, spec)["output_tokens"]
    return output * result["target"].get("gpus", 1) / level["output_tok_per_s"]


def session_point(result, slo, *, rows=None):
    """Select a cost basis from the same verified request cohorts used in studies."""
    criteria = {k: v for k, v in slo.items() if k.startswith("llm_")}
    if result.get("run", {}).get("criteria") != criteria:
        return None, False
    if rows is None:
        rows = list(tutor_rows(result, None))
    chosen = selections(rows)["cost_basis"]
    for level, row in zip(result["levels"], rows):
        if row["load_id"] == chosen:
            return level, True
    return None, False


def tutor_rows(data, price, tpot_ms=None):
    run = data.get("run", {})
    policy = dict(run.get("criteria") or {})
    if tpot_ms is not None:
        policy["llm_tpot_p95_ms"] = tpot_ms
    cards = data.get("target", {}).get("gpus")
    trial = run.get("id") or digest(data)
    for i, level in enumerate(data["levels"]):
        recorded = level.get("measurement", {})
        m = rescore(level, policy, policy_changed=policy != run.get("criteria"))
        worst = m.get("worst_client") or {}
        seconds = recorded.get("duration_s")
        gpu_s = cards * seconds if cards and seconds else None
        passed = m.get("joint_passed")
        yield dict(load_id=level.get("load_id", f"{trial}/{i}"), clients=level["concurrency"],
                   recorded=recorded.get("status"), status=m["status"], reason=m["stop_reason"],
                   ttft_p95_s=(level.get("ttft_s") or {}).get("p95"),
                   tpot_p95_ms=(level.get("tpot_ms") or {}).get("p95"),
                   issued=recorded.get("issued"), completed=recorded.get("completed"), on_time=passed,
                   on_time_per_min=m.get("joint_passes_per_min"), worst_pass=worst.get("joint_passed"),
                   worst_issued=worst.get("issued"), output_tok_s=level.get("output_tok_per_s"),
                   gpu_seconds=gpu_s, usd_per_1000_on_time=(
                       gpu_s*price*1000/(3600*passed) if gpu_s and passed and price is not None else None),
                   policy=policy, client_details=m.get("clients", []))


def selections(rows):
    """Keep decisions scoped to one deployment sweep, even in a multi-file study."""
    qualified = [r for r in rows if r["status"] == "qualified"]

    def pick(options, key):
        best = max((r for r in options if r.get(key) is not None), key=lambda r: r[key], default=None)
        return best["load_id"] if best else None

    return {"highest_passing_load": pick(qualified, "clients"),
            "peak_output": pick(rows, "output_tok_s"),
            "best_on_time_rate": pick(qualified, "on_time_per_min"),
            "cost_basis": pick([r for r in qualified if (r.get("output_tok_s") or 0) > 0], "output_tok_s")}


def decision_text(data, rows):
    if not rows:
        return []
    by_id = {r["load_id"]: r["clients"] for r in rows}
    summary = ", ".join(f"{name.replace('_',' ')} {by_id.get(key, 'unknown')}"
                        for name, key in selections(rows).items())
    lines = [f"{data['target_name']} · tutoring clients · {summary}."]
    for r in rows:
        if r["worst_issued"] is None:
            lines.append(f"{r['clients']} clients · per-client timing unavailable.")
            continue
        cost = r["usd_per_1000_on_time"]
        amount = f"${cost:.4f}" if cost is not None else "unknown"
        lines.append(f"{r['clients']} clients · worst client {r['worst_pass']}/{r['worst_issued']} on time · "
                     f"{round(r['gpu_seconds'], 2) if r['gpu_seconds'] else 'unknown'} GPU-s · {amount} per 1,000 on-time turns in the measured window.")
    return lines
