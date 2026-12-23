"""Keep comparison inputs separate from deployment settings and price scenarios."""
from bench.evidence.records import digest

PROTOCOL_VERSION = 2

# Each entry lists required input fields and required load settings.
REQUIRED = {
    "asr": (("workload_sha256",), ("latency_samples", "batch_sizes", "throughput_audio_min_per_batch")),
    "served_asr": (("workload_sha256", "manifest_sha256", "users", "seed"), ("requests", "timeout_s")),
    "ocr": (("workload_sha256",), ("workers", "passes", "pages_per_worker")),
    "tts/hf": (("workload_sha256",), ("repeats",)),
    "tts/vllm": (("workload_sha256", "tokens_per_audio_s"),
                 ("duration_s", "warmup_s", "concurrency", "max_tokens", "stop")),
    "tts_waveform": (("workload_sha256", "arrival_pattern", "arrival_seed", "buffer_s"), ("users", "repeats")),
    "llm_sessions": (("workload_sha256", "profile", "profile_name", "think_time_s", "force_output_length", "seed"),
                     ("concurrency", "duration_s", "warmup_turns", "request_timeout_s", "max_retries_per_turn")),
    "standard": (("dataset", "request_rate", "seed"), ("concurrency", "planned_prompts", "max_warmups")),
    "full-context": (("dataset_sha256", "seed"), ("contexts", "concurrency", "output_tokens", "retrieval")),
}


def protocol(data, *, include_seed=True):
    """Return no identity when the evidence cannot establish comparable inputs."""
    run = data.get("run") or {}
    if data.get("bench") == "tutor_judge":
        rubric = (data.get("rubric") or {}).get("sha256")
        if not rubric or not data.get("conversations_sha256") or data.get("score") is None:
            return None
        return digest([rubric, data["conversations_sha256"], data.get("judge_model"), data.get("judge_revision"),
                       data.get("conversations"), [r["id"] for r in data.get("grades", []) if "score" in r]])
    bench = data.get("bench")
    kind = f"tts/{data.get('mode')}" if bench == "tts" else bench
    if kind not in REQUIRED or not run.get("criteria") or not run.get("workload"):
        return None
    fields, settings = REQUIRED[kind]
    stop = run.get("stop_condition")
    if not isinstance(stop, dict) or any(stop.get(key) is None for key in settings):
        return None
    values = {"kind": kind, "workload": run["workload"], "criteria": run["criteria"], "stop": stop}
    for key in set(fields) | {"input_origin", "dataset", "dataset_sha256", "manifest_sha256", "arrival_rate_per_s"}:
        if key in run and key in data and run[key] != data[key]:
            return None
        value = data.get(key, run.get(key))
        if key in fields and (value is None or value == "" or value == [] or value == {}):
            return None
        values[key] = value
    if bench == "standard":
        if values["dataset"] == "random":
            if not data.get("dataset_desc"):
                return None
            values["dataset_desc"] = data["dataset_desc"]
        elif values["dataset"] != "sharegpt" or not values["dataset_sha256"]:
            return None
        plan = stop["planned_prompts"]
        if (not isinstance(plan, list) or not plan or not isinstance(stop["concurrency"], list)
                or len(plan) != len(stop["concurrency"]) or any(type(n) is not int or n < 1 for n in plan)):
            return None
        observed = [row.get("planned") for row in data.get("measurements", [])]
        if observed != plan[:len(observed)]:
            return None
    if bench == "llm_sessions" and not isinstance(values["force_output_length"], bool):
        return None
    if not include_seed:
        values.pop("seed", None)
    serving = data.get("serving") or run.get("serving") or {}
    values["cache_state"] = serving.get("cache_state")
    return digest(values)
