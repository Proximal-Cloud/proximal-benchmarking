"""One view of every model and the workloads it can serve (roadmap 1.6).

LLMs come from config/llm_targets.yaml (+ hosted price from spec.yaml), the
speech/OCR models and the workload list from config/models.yaml. Both end up in the
same `models` dict with the same fields, so the rest of the app treats them alike."""
from __future__ import annotations

from . import config  # noqa: F401  (puts bench/ on sys.path)
from common import load_yaml  # noqa: E402

LLM_WORKLOADS = ["socratic", "chatbot_sharegpt"]
DEFAULT_LLM_ENGINE = "vLLM"     # an llm_targets.yaml model can set its own `engine:` (for example SGLang)


# Same rule as have_model in scripts/env.sh: an interrupted download can leave a
# snapshot that only has config.json or the tokenizer. A real weight file is
# larger than 1 MB.
_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")
_WEIGHT_MIN_BYTES = 1_000_000


def have_weights(repo: str) -> bool:
    """True when the Hugging Face cache holds a weight file for this repo.

    Shares the check in scripts/env.sh (`have_model`): a snapshot directory is
    not enough. The file has to be a .safetensors, .bin, .pt or .gguf above 1 MB.
    """
    snap = config.HF_HOME / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots"
    if not snap.is_dir():
        return False
    for path in snap.rglob("*"):
        if not path.is_file() or not path.name.endswith(_WEIGHT_SUFFIXES):
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _WEIGHT_MIN_BYTES:
            return True
    return False


def load_registry() -> dict:
    """Every model and workload the app knows, in one dict: `models` (LLMs and speech / OCR
    models alike, each with name, repo, engine, GPUs, workloads and hosted price), `workloads`,
    the session `profiles`, and the minutes to allow for loading an LLM."""
    reg = load_yaml("models.yaml")
    targets = load_yaml("llm_targets.yaml")
    spec = load_yaml("spec.yaml")
    prices = (spec.get("api_reference") or {}).get("llm") or {}
    models = {}
    for name, m in (targets.get("models") or {}).items():
        models[name] = {"name": m.get("name", name), "repo": m.get("repo"), "engine": m.get("engine", DEFAULT_LLM_ENGINE), "gpus": m.get("gpus", 1),
                        "kind": "llm", "workloads": m.get("workloads") or LLM_WORKLOADS,
                        "hosted_price": prices.get(m.get("api_price")), "base_url": m.get("base_url")}
    for name, m in (reg.get("models") or {}).items():
        models[name] = {**m, "kind": "speech"}
    # A model is ready only when its own weights and every repo it needs at run time are in
    # the cache (`required_repos` in models.yaml, for example the TTS audio decoder). Benchmark
    # runs are offline, so a missing one cannot be fetched during the run.
    for m in models.values():
        repos = ([m["repo"]] if m.get("repo") else []) + list(m.get("required_repos") or [])
        m["missing_repos"] = [repo for repo in repos if not have_weights(repo)]
        m["downloaded"] = bool(m.get("repo")) and not m["missing_repos"]
    return {"workloads": reg["workloads"], "models": models, "profiles": targets.get("profiles") or {},
            "llm_load_minutes": reg.get("llm_load_minutes", 6)}
