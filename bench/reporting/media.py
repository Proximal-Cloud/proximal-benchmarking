"""Project native media results without equating offline speed and live service."""
from bench.evidence.records import digest
from bench.workloads.asr.scoring import served_pass
from bench.workloads.ocr.scoring import checks


def media_rows(data):
    run = data.get("run", {})
    trial = run.get("id") or data.get("run_id") or digest(data)
    kind = data["bench"]
    policy = run.get("criteria") or {}
    origin = data.get("input_origin") or run.get("input_origin")
    for i, level in enumerate(data.get("levels", [])):
        row = dict(load_id=level.get("load_id", f"{trial}/{i}"), policy=policy,
                   rate=level.get("audio_s_per_s"), unit="audio s/s",
                   clients=level.get("users"), planned=level.get("planned"),
                   seconds=level.get("wall_s"), issued=level.get("issued"))
        if kind == "served_asr":
            limit = data.get("limit_s")
            scores = level.get("quality", {}).values()
            words = sum(item["words"] for item in scores)
            wer = sum(item["word_errors"] for item in scores)/words if words else None
            passed = served_pass(level, limit) if limit is not None else None
            row.update(issued=level["sent"], completed=level["completed"],
                       p95_s=level["e2e_s"].get("p95"), timing="upload to transcript",
                       on_time_audio_s_per_s=level.get("on_time_audio_s_per_s"),
                       wer=wer)
        elif kind == "tts_waveform":
            count = level.get("live_passed")
            passed = count == level["planned"] if level.get("planned") and count is not None else None
            row.update(completed=level["ok"], on_time=count, timing="audible start including queue",
                       p95_s=level.get("scheduled_audible_start_s", {}).get("p95"))
        elif kind == "ocr":
            limit = policy.get("latency_p95_s_max")
            passed = all(checks(level, limit).values()) if limit is not None and row["planned"] else None
            row.update(unit="pages/s", rate=level["pages_per_s"], clients=level["workers"],
                       completed=level.get("pages"), on_time=level.get("on_time"),
                       p95_s=level["latency_s"].get("p95"), timing="page",
                       region_cer=level.get("quality", {}).get("region_cer"))
        else:
            raise ValueError(f"unsupported live workload {kind}")
        if origin in ("synthetic", "placeholder", "demo"):
            row.update(status="smoke only")
        elif passed is None or not origin:
            row.update(status="insufficient evidence")
        else:
            row.update(status="qualified" if passed else "failed")
        yield row
