"""One timing rule for live tutoring and saved request cohorts."""
from collections import defaultdict
from math import isfinite
from statistics import median

from bench.evidence.records import measurement

REQUIRED = {"llm_tpot_p95_ms", "llm_ttft_p95_s", "llm_min_joint_pass_fraction",
            "llm_max_error_fraction_exclusive"}


def valid_timing(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def complete_attempts(requests):
    seen = set()
    request_ids = set()
    for r in requests:
        key = r.get("session"), r.get("attempt")
        if (not isinstance(key[0], str) or not key[0] or type(key[1]) is not int
                or key in seen or not r.get("outcome")):
            return False
        seen.add(key)
        if "request_id" in r:
            request_id = r["request_id"]
            if not isinstance(request_id, str) or not request_id or request_id in request_ids:
                return False
            request_ids.add(request_id)
        if r["outcome"] == "completed":
            if not valid_timing(r.get("ttft_s")):
                return False
            if r.get("completion_tokens") == 1 and r.get("tpot_ms") is None:
                continue
            if not valid_timing(r.get("tpot_ms")):
                return False
    return True


def score(requests, concurrency, seconds, policy, *, available, warm):
    def passes(r):
        return (r["outcome"] == "completed" and r.get("ttft_s") is not None
                and r["ttft_s"] <= policy["llm_ttft_p95_s"]
                and r.get("tpot_ms") is not None and r["tpot_ms"] <= policy["llm_tpot_p95_ms"])

    issued = len(requests)
    completed = sum(r["outcome"] == "completed" for r in requests)
    if not complete_attempts(requests):
        row = measurement(f"concurrency {concurrency}", issued, completed, seconds,
                          checks={}, stop_reason="incomplete request records")
        row.update(joint_passed=None, joint_passes_per_min=None, clients=[], worst_client=None)
        return row
    joint = sum(map(passes, requests))
    checks = dict(endpoint_available=available, warmup_completed=warm,
                  joint_latency=joint / issued >= policy["llm_min_joint_pass_fraction"] if issued else None,
                  error_fraction=(issued-completed) / issued < policy["llm_max_error_fraction_exclusive"] if issued else None)
    row = measurement(f"concurrency {concurrency}", issued, completed, seconds, checks=checks,
                      stop_reason="endpoint_failed" if available is False else "duration_elapsed")
    if requests and all("source_index" in r and "source_turn" in r for r in requests):
        row["unique_inputs"] = len({(r["source_index"], r["source_turn"]) for r in requests})
    row.update(joint_passed=joint, joint_passes_per_min=60*joint/seconds if seconds else None)
    groups = defaultdict(list)
    for turn in requests:
        groups[turn["session"]].append(turn)
    clients = []
    for session, turns in sorted(groups.items()):
        ok = [r for r in turns if r["outcome"] == "completed"]
        durations = [r["t_end"]-r["t_start"] for r in ok if "t_end" in r and "t_start" in r]
        gaps = [r["max_chunk_gap_s"] for r in ok if r.get("max_chunk_gap_s") is not None]
        client = dict(session=session, issued=len(turns), joint_passed=sum(map(passes, turns)),
                      median_e2e_s=median(durations) if durations else None, max_chunk_gap_s=max(gaps, default=None))
        for key in ("ttft_s", "tpot_ms"):
            values = [r[key] for r in ok if r.get(key) is not None]
            client["median_"+key] = median(values) if values else None
        clients.append(client)
    row["clients"] = clients
    row["worst_client"] = min(clients, key=lambda c: c["joint_passed"]/c["issued"], default=None)
    return row


def rescore(level, policy, *, policy_changed=False):
    """A percentile or a partial list cannot establish a joint pass rate."""
    recorded = level.get("measurement", {})
    requests = level.get("requests") or []
    checks = recorded.get("checks", {})
    seconds = recorded.get("duration_s")
    if not REQUIRED <= policy.keys():
        return {"status": "insufficient evidence", "stop_reason": "missing recorded criteria"}
    if (not isinstance(requests, list) or not requests or not all(isinstance(r, dict) for r in requests)
            or len(requests) != recorded.get("issued") or not valid_timing(seconds) or not seconds
            or sum(r.get("outcome") == "completed" for r in requests) != recorded.get("completed")):
        return {"status": "insufficient evidence", "stop_reason": "incomplete request records"}
    row = score(requests, level["concurrency"], seconds, policy,
                available=checks.get("endpoint_available"), warm=checks.get("warmup_completed"))
    if row["status"] == "insufficient evidence":
        return row
    # Never promote a previously rejected load unless evaluating a different policy.
    if not policy_changed and row["status"] == "qualified" and recorded.get("status") != "qualified":
        row["status"] = "insufficient evidence"
        row["stop_reason"] = "conflicting recorded status"
        return row
    row["stop_reason"] = recorded.get("stop_reason")
    if row["stop_reason"] != "duration_elapsed":
        row["status"] = "failed"
    return row
