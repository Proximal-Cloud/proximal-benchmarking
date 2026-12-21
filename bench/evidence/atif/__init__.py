"""Export one sanitized agent session as ATIF v2 events and a consolidated trajectory."""

import math
import re

from .writer import write

COUNTS = ("input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens")
FIELDS = {*COUNTS, "id", "timestamp", "role", "model", "cost_usd", "cost_source", "outcome"}


def events(session):
    from atif import v2

    if set(session) != {"session_id", "calls"} or not session["calls"]:
        raise ValueError("Expected a session ID and a nonempty list of calls")
    seen = set()
    for index, call in enumerate(session["calls"]):
        retry = call.get("retry_of")
        if set(call) != (FIELDS | {"retry_of"} if retry is not None else FIELDS):
            raise ValueError("Only the documented call fields are permitted")
        for label in (session["session_id"], call["id"], call["model"]):
            if not isinstance(label, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/-]{0,95}", label):
                raise ValueError("Use short, public identifiers")
        if call["id"] in seen or (retry is not None and retry not in seen):
            raise ValueError("Duplicate ID or unknown retry parent")
        seen.add(call["id"])
        if call["role"] not in ("main", "helper") or call["outcome"] not in (
            "completed",
            "timed_out",
            "errored",
        ):
            raise ValueError("Unexpected call role or outcome")
        if any(type(call[k]) is not int or call[k] < 0 for k in COUNTS):
            raise ValueError("Token counts must be nonnegative integers")
        if (
            call["cache_read_tokens"] > call["input_tokens"]
            or call["reasoning_tokens"] > call["output_tokens"]
        ):
            raise ValueError("Cached and reasoning tokens must be subsets of the respective totals")
        cost = call["cost_usd"]
        if (
            type(cost) not in (float, int)
            or not math.isfinite(cost)
            or cost < 0
            or call["cost_source"] not in ("reported", "estimated")
        ):
            raise ValueError("Each call requires a nonnegative cost and its basis")
        if index == 0:
            yield v2.TrajectoryEvent(
                event_id="start",
                timestamp=call["timestamp"],
                trajectory=v2.TrajectoryPatch(agent=v2.AgentMetadataPatch(name="proximal")),
            )
        metrics = v2.StepMetrics(**{k: call[k] for k in (*COUNTS, "cost_usd", "cost_source")})
        step = v2.StepEvent(
            source="agent",
            model=v2.ModelMetadata(name=call["model"]),
            content=[v2.ContentPartEvent(text="[redacted]")],
            metrics=metrics,
            stop_reason=call["outcome"],
            extensions={"com.proximal.benchmark": {"role": call["role"], "retry_of": retry}},
        )
        yield v2.TrajectoryEvent(
            event_id=f"call-{index}", timestamp=call["timestamp"], response_id=call["id"], step=step
        )
    status = "completed" if call["outcome"] == "completed" else "failed"
    yield v2.TrajectoryEvent(
        event_id="end", timestamp=call["timestamp"], trajectory=v2.TrajectoryPatch(status=status)
    )


def export(session, output):
    """Validate a sanitized call ledger before publishing either file."""
    write(output, [(session["session_id"], list(events(session)))], name="session")
    return output / "session.atif.jsonl"
