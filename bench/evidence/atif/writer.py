"""Publish validated ATIF pairs only after the native evidence is durable."""

import tempfile
import time
from pathlib import Path

import atif
from atif import v2

from bench.evidence.records import save_json


def write(output, groups, *, name=None, unavailable=(), judge_cost=None):
    started = time.perf_counter()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        events = folder / ((name or "events") + ".atif-e.jsonl")
        traces = folder / ((name or "trajectories") + ".atif.jsonl")
        sessions = steps = 0
        with atif.EventWriter(events, auto_seq=True) as writer:
            for identity, group in groups:
                sessions += 1
                for event in group:
                    steps += int(event.step is not None)
                    writer.write(v2.EventRecord(trajectory_id=identity, event=event))
        if steps:
            atif.dump(atif.consolidate(atif.load(events)), traces)
            for path in (events, traces):
                findings = atif.validate(path)
                if findings:
                    raise ValueError(f"Invalid {path.name}: {findings[:3]}")
        elif events.exists():
            events.unlink()
        manifest = dict(
            schema="ATIF-v2.0",
            trajectories=sessions,
            steps=steps,
            unavailable=list(unavailable),
            export_s=time.perf_counter() - started,
        )
        if type(judge_cost) in (int, float) and judge_cost >= 0:
            manifest["judge_cost_usd"] = judge_cost
        save_json(folder / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(output)
        folder.rename(output)
    return manifest
