"""Append-only attempt log with no prompts, responses or error text."""
import json
import time
from pathlib import Path


def event(file, **fields):
    file.write(json.dumps({"time": time.time(), **fields}) + "\n")
    file.flush()


FIELDS = ("session", "episode", "source_index", "source_turn", "attempt", "retry_of", "t_start", "t_end",
          "ttft_s", "tpot_ms", "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens",
          "compacted", "max_chunk_gap_s")


def outcome(record):
    if record["ok"]:
        return "completed"
    return {"request_timeout": "timeout", "drain_timeout": "cancelled"}.get(record.get("error"), "failed")


def retryable(record):
    """Only a timed-out attempt with no prior retry can be repeated."""
    return outcome(record) == "timeout" and not record.get("retry_of")


def request(record):
    return {**{k: record[k] for k in FIELDS if k in record},
            "request_id": record["request_id"], "outcome": outcome(record), "retry_eligible": retryable(record)}


class Journal:
    def __init__(self, output, run):
        path = Path(output).with_suffix(f".{run['id']}.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("x")
        run["journal"] = path.name
        event(self.file, phase="trial", run=run)

    def write(self, phase, **fields):
        event(self.file, phase=phase, **fields)


def reconcile(path):
    """A torn final line may follow a crash. Preserve every complete attempt."""
    attempts = {}
    with Path(path).open() as f:
        for line in f:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["phase"] not in ("started", "finished"):
                continue
            key = row["request_id"]
            if row["phase"] == "started":
                if key in attempts:
                    raise ValueError("duplicate request start")
                parent = row.get("retry_of")
                if parent and (parent not in attempts or attempts[parent]["outcome"] in {"unfinished", "completed"}):
                    raise ValueError("retry must follow a failed attempt")
                attempts[key] = dict(row, outcome="unfinished")
            elif key not in attempts or attempts[key]["outcome"] != "unfinished":
                raise ValueError("unmatched request finish")
            else:
                attempts[key].update(row)
    return list(attempts.values())
