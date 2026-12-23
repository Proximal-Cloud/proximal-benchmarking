"""Resolve GPU prices from the recorded machine and scenario overrides."""
import os

from bench.core.hardware import gpu_names


def machine_price(spec: dict, machine: dict, machine_override: str | None = None,
                  price_override: float | None = None) -> dict:
    """$ per GPU-hour for the machine the results came from, by machine TYPE.

    Machine: --machine on the command line, else MACHINE saved with the results
    (machine_info's "machine_type"), else the first entry of spec `machines` whose
    `hosts` globs match the hostname, else `default_machine`.
    Price: --usd-per-gpu-hour, else that machine's usd_per_gpu_hour."""
    import fnmatch

    machines = spec.get("machines") or {}
    host = (machine or {}).get("host", "")
    key, why = None, ""
    if machine_override:
        key, why = machine_override, "--machine on the command line"
    elif (machine or {}).get("machine_type"):
        key, why = machine["machine_type"], "MACHINE set when the benchmark ran"
    else:
        for k, m in machines.items():
            if any(fnmatch.fnmatch(host.lower(), g.lower()) for g in (m.get("hosts") or [])):
                key, why = k, f"hostname {host} matches machines.{k}.hosts"
                break
    if key is None:
        key, why = spec.get("default_machine"), "default_machine (MACHINE wasn't set and the hostname didn't match)"
    if key not in machines and price_override is not None:
        return {"machine": key, "label": os.environ.get("TF_MACHINE_LABEL") or key, "usd_per_gpu_hour": float(price_override),
                "source": "--usd-per-gpu-hour on the command line", "why_machine": why, "gpus": gpu_names(machine),
                "all": {k: {"label": v.get("label", k), "usd_per_gpu_hour": float(v["usd_per_gpu_hour"])}
                        for k, v in machines.items()}}
    if key not in machines:
        raise SystemExit(f"machine {key!r} is not in spec.yaml machines: (have: {', '.join(machines)})")
    m = machines[key]
    # TF_MACHINE_LABEL: the label set for this machine in the web app, which wins over spec.yaml's.
    out = {"machine": key, "label": os.environ.get("TF_MACHINE_LABEL") or m.get("label", key), "usd_per_gpu_hour": float(m["usd_per_gpu_hour"]),
           "source": f"machines.{key} in spec.yaml", "why_machine": why,
           "gpus": gpu_names(machine), "all": {k: {"label": v.get("label", k), "usd_per_gpu_hour": float(v["usd_per_gpu_hour"])}
                                               for k, v in machines.items()}}
    if price_override is not None:
        out["usd_per_gpu_hour"], out["source"] = float(price_override), "--usd-per-gpu-hour on the command line"
    return out
