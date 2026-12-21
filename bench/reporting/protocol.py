"""Keep comparison inputs separate from deployment settings and price scenarios."""
from evidence.records import digest


def protocol(data):
    run = data.get("run", {})
    fields = ("profile", "profile_name", "think_time_s", "force_output_length", "dataset", "seed",
              "workload_sha256", "dataset_sha256", "manifest_sha256", "input_origin", "mode")
    values = {key: data[key] for key in fields if key in data}
    for key in ("criteria", "stop_condition", "input_origin", "workload_sha256"):
        if run.get(key) is not None:
            values[key] = run[key]
    return digest(values) if values else None
