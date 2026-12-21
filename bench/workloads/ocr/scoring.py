"""Evaluate the fixed page plan independently of text quality."""
def checks(level, limit):
    p95 = level["latency_s"].get("p95")
    return {"all_pages_complete": bool(level["pages"] and level["pages"] == level.get("planned")
                                       and not level["errors"] and level["stop_reason"] == "page_limit"),
            "latency": p95 <= limit if p95 is not None else None}
