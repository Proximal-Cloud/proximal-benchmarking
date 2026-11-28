"""One view of every model and the workloads it can serve (roadmap 1.6).

LLMs come from config/llm_targets.yaml (+ hosted price from spec.yaml), the
speech/OCR models and the workload list from config/models.yaml."""
from __future__ import annotations

from . import config  # noqa: F401  (puts bench/ on sys.path)
from common import load_yaml  # noqa: E402

LLM_WORKLOADS = ["socratic", "chatbot_sharegpt"]


def have_weights(repo: str) -> bool:
    return any((config.HF_HOME / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots").glob("*/"))


def load() -> dict:
    reg = load_yaml("models.yaml")
    targets = load_yaml("llm_targets.yaml")
    spec = load_yaml("spec.yaml")
    prices = (spec.get("api_reference") or {}).get("llm") or {}
    models = {}
    for name, m in (targets.get("models") or {}).items():
        models[name] = {"name": m.get("name", name), "repo": m.get("repo"), "engine": "vLLM", "gpus": m.get("gpus", 1),
                        "kind": "llm", "workloads": m.get("workloads") or LLM_WORKLOADS,
                        "hosted_price": prices.get(m.get("api_price")), "base_url": m.get("base_url")}
    for name, m in (reg.get("models") or {}).items():
        models[name] = {**m, "kind": "speech"}
    for m in models.values():
        m["downloaded"] = bool(m.get("repo")) and have_weights(m["repo"])
    return {"workloads": reg["workloads"], "models": models, "profiles": targets.get("profiles") or {},
            "llm_load_minutes": reg.get("llm_load_minutes", 6)}
