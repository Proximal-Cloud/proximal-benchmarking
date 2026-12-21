"""Online transcription includes queue and upload latency."""
def served_pass(level, limit):
    p95 = level["e2e_s"].get("p95")
    return bool(level["sent"] and level["completed"] == level["sent"] and p95 is not None and p95 <= limit)
