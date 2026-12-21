"""Keep comparison inputs separate from deployment settings and price scenarios."""
from bench.evidence.records import digest


def protocol(data):
    run = data.get("run", {})
    if data.get("bench") == "tutor_judge":
        rubric = (data.get("rubric") or {}).get("sha256")
        if not rubric or not data.get("conversations_sha256") or data.get("score") is None:
            return None
        return digest([rubric, data["conversations_sha256"], data.get("judge_model"), data.get("judge_revision"),
                       data.get("conversations"), [r["id"] for r in data.get("grades", []) if "score" in r]])
    fields = ("request_rate", "dataset_desc", "profile", "profile_name", "think_time_s", "force_output_length", "dataset", "seed",
              "workload_sha256", "dataset_sha256", "manifest_sha256", "input_origin", "mode")
    values = {key: data[key] for key in fields if key in data}
    for key in ("criteria", "stop_condition", "input_origin", "workload_sha256"):
        if run.get(key) is not None:
            values[key] = run[key]
    return digest(values) if values else None
