"""Run plans (roadmap 1.6): a grid of workloads against models, saved as YAML so
the same run can be repeated from the UI or the command line.

    name: quick-cdac
    machine: cdac                 # key from spec.yaml `machines:` or one added in the UI
    mode: quick                   # quick | full
    engine: vllm                  # vllm | demo (mock server + fixtures, no GPU; numbers are not real)
    repeats: 1                    # 3 = run three times and report the middle result
    profile: socratic             # session shape from llm_targets.yaml `profiles:`
    compaction: true              # false = keep the whole session history (no summarising);
                                  #   the longest prompt must then fit serving.max_model_len
    judge: false                  # true = after the tutor benchmark, a judge model scores the tutor's
                                  #   replies to the test conversations (config/judge.yaml)
    cells:                        # workload -> models
      socratic: [gemma31b-w4]
      chatbot_sharegpt: [gemma31b-w4]
      asr: [indic-transcribe]
      tts: [indic-speak]
      ocr: [indic-ocr]
    gpus: {llm: "0", speech: "2"} # optional; defaults: first GPU for LLMs, last for the rest
    serving: {prefix_cache: true, kv_fp8: false, max_seqs: 64, max_model_len: 40960}
    levels: {socratic: [2, 8]}    # optional: load levels per workload, replacing the mode's defaults

The machine is only used on the command line: the web app always runs plans on the
server it is installed on (one app per server).
"""
from __future__ import annotations

import math
import os
import re
import urllib.parse
from pathlib import Path

import yaml

from . import config, registry

MODES = ("quick", "full")
ENGINES = ("vllm", "demo")
# Same arguments scripts/run_all.sh uses for QUICK=1 and for the full run.
LEVELS = {
    "quick": {"socratic": [2, 8], "chatbot_sharegpt": [2, 8], "tts": [1, 8, 32], "ocr": [1, 4]},
    "full": {"socratic": [2, 4, 8, 16], "chatbot_sharegpt": [2, 4, 8, 16], "tts": [1, 4, 8, 16, 32, 64], "ocr": [1, 2, 4, 8]},
}
SERVING = {"prefix_cache": True, "kv_fp8": False, "max_seqs": 64, "max_model_len": 40960}   # = scripts/serve_llm.sh defaults
# The batched TTS benchmark serves Indic-Speak with scripts/serve_llm.sh, on this port
# (bench/tts_bench.py --base-url default).
TTS_SERVER, TTS_PORT = "indic-speak", 8004


class PlanError(ValueError):
    pass


def turns_per_session(prof: dict) -> int:
    """Turns in one tutoring session; without compaction the history resets when a session ends."""
    return int(prof.get("turns_per_session") or prof.get("turns_per_student_day") or 1)


def longest_prompt(prof: dict, compaction: bool) -> int:
    """Upper bound on one request's prompt tokens for a session profile.
    With compaction the history is summarised before the prompt passes compact_at_tokens;
    without it the last turn of a session carries the whole session."""
    if compaction:
        return int(prof["compact_at_tokens"])
    per_turn = prof["turn_new_input_tokens"] + prof["turn_output_tokens"]
    return int(prof["system_prompt_tokens"] + (turns_per_session(prof) - 1) * per_turn + prof["turn_new_input_tokens"])


def slug(s: str) -> str:
    """A name made safe for file names and keys: letters, digits, '_', '.' and '-' only,
    other characters turned into '-', at most 60 characters."""
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(s or "")).strip("-.")[:60]


def normalize(raw: dict, reg: dict | None = None) -> dict:
    """Validate a plan and fill in defaults. Raises PlanError with a message a user can act on."""
    reg = reg or registry.load_registry()
    if not isinstance(raw, dict):
        raise PlanError("a plan must be a mapping")
    p = {"name": slug(raw.get("name")) or "plan", "machine": slug(raw.get("machine")) or None,
         "mode": raw.get("mode", "quick"), "engine": raw.get("engine", "vllm"),
         "repeats": int(raw.get("repeats", 1) or 1), "profile": raw.get("profile", "socratic"),
         "compaction": bool(raw.get("compaction", True)), "judge": bool(raw.get("judge", False)), "note": str(raw.get("note") or "")[:500]}
    if p["mode"] not in MODES:
        raise PlanError(f"mode must be one of {MODES}")
    if p["engine"] not in ENGINES:
        raise PlanError(f"engine must be one of {ENGINES} (SGLang isn't wired in yet)")
    if not 1 <= p["repeats"] <= 5:
        raise PlanError("repeats must be between 1 and 5")
    if p["profile"] not in reg["profiles"]:
        raise PlanError(f"profile {p['profile']!r} is not in llm_targets.yaml (have: {', '.join(reg['profiles'])})")

    cells = {}
    for w, models in (raw.get("cells") or {}).items():
        if w not in reg["workloads"]:
            raise PlanError(f"unknown workload {w!r}")
        if reg["workloads"][w].get("planned"):
            raise PlanError(f"workload {w!r} is planned but has no benchmark yet")
        models = [models] if isinstance(models, str) else list(models or [])
        for m in models:
            if m not in reg["models"]:
                raise PlanError(f"unknown model {m!r}")
            if w not in reg["models"][m]["workloads"]:
                raise PlanError(f"{m} can't serve the {w} workload")
        if models:
            cells[w] = models
    if not cells:
        raise PlanError("tick at least one workload x model cell")
    p["cells"] = cells
    if p["judge"] and "socratic" not in cells:
        raise PlanError("the tutor judge scores the Socratic tutor: tick that workload, or turn the judge off")

    g = raw.get("gpus") or {}
    p["gpus"] = {k: str(g[k]) for k in ("llm", "speech") if g.get(k) not in (None, "")}
    for k, v in p["gpus"].items():
        if not re.fullmatch(r"\d+(,\d+)*", v):
            raise PlanError(f"gpus.{k} must be GPU indices like 0 or 1,2")
    s = {**SERVING, **(raw.get("serving") or {})}
    p["serving"] = {"prefix_cache": bool(s["prefix_cache"]), "kv_fp8": bool(s["kv_fp8"]), "max_seqs": int(s["max_seqs"]),
                    "max_model_len": int(s["max_model_len"])}
    if not 1 <= p["serving"]["max_seqs"] <= 2048:
        raise PlanError("serving.max_seqs must be between 1 and 2048")
    if not 4096 <= p["serving"]["max_model_len"] <= 262144:
        raise PlanError("serving.max_model_len must be between 4,096 and 262,144 tokens")
    if "socratic" in cells and p["engine"] != "demo":
        prof = reg["profiles"][p["profile"]]
        need = longest_prompt(prof, p["compaction"]) + prof["turn_output_tokens"]
        if need > p["serving"]["max_model_len"]:
            fix = "turn compaction on, or raise" if not p["compaction"] else "raise"
            raise PlanError(f"the {p['profile']} session reaches ~{need:,} tokens (prompt + reply), more than the server's "
                            f"context of {p['serving']['max_model_len']:,}: {fix} serving.max_model_len to at least {need:,}")
    levels = {}
    for w, lv in (raw.get("levels") or {}).items():
        if w in LEVELS["full"]:
            values = parse_levels(w, lv)
            if values:
                levels[w] = values
    p["levels"] = levels
    if raw.get("usd_per_gpu_hour") not in (None, ""):
        p["usd_per_gpu_hour"] = parse_price(raw["usd_per_gpu_hour"])
    return p


def parse_levels(workload: str, raw) -> list[int]:
    """Load levels as a list of whole numbers from 1 to 4096: a list, one number, or text such as
    "2, 8" or "2 8" (what someone types on the Run page). Blank = []. Raises PlanError otherwise."""
    if raw is None or raw == "" or raw == []:
        return []
    if isinstance(raw, str):
        values = re.findall(r"[^,\s]+", raw)
    elif isinstance(raw, (list, tuple)):
        values = list(raw)
    else:
        values = [raw]
    if any(isinstance(x, bool) or not re.fullmatch(r"[0-9]+", str(x).strip()) for x in values):
        raise PlanError(f"levels.{workload} must be whole numbers separated by commas, like 2, 8")
    numbers = [int(str(x).strip()) for x in values]
    if any(not 1 <= x <= 4096 for x in numbers):
        raise PlanError(f"levels.{workload} must be between 1 and 4096")
    return numbers


def parse_price(raw) -> float:
    """A plan's own $ per GPU-hour: a number above 0 and below 1000, the range the Machine page
    accepts. Raises PlanError otherwise."""
    try:
        price = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise PlanError("usd_per_gpu_hour must be a number of US$ per GPU-hour") from None
    if not math.isfinite(price) or not 0 < price < 1000:
        raise PlanError("usd_per_gpu_hour must be above 0 and below 1000")
    return price


def llm_models(plan: dict) -> list[str]:
    """The LLMs the plan serves: the models of its socratic and chatbot_sharegpt cells,
    each once, in plan order."""
    out = []
    for w in ("socratic", "chatbot_sharegpt"):
        for m in plan["cells"].get(w, []):
            if m not in out:
                out.append(m)
    return out


def has_speech(plan: dict) -> bool:
    """True when the plan has an ASR, TTS or OCR cell (the workloads that run on the speech GPU)."""
    return any(w in plan["cells"] for w in ("asr", "tts", "ocr"))


def gpu_ids(plan: dict, n_gpus: int) -> dict:
    """GPU indices each half of the plan asks for (run_all.sh defaults: LLM on 0, the rest on the last GPU).
    The GPUs an LLM actually uses can be more: see llm_gpu_ids()."""
    return {"llm": plan["gpus"].get("llm", "0"), "speech": plan["gpus"].get("speech", str(max(1, n_gpus) - 1))}


def model_gpus(model: str, requested: str, n_gpus: int, backend: str) -> str:
    """The GPUs a model is served on, as model_gpus in scripts/env.sh decides: on Intel (xpu) one
    32 GB card can't hold gemma31b-w4 with its 40K context, so a single index becomes that card
    and the next one, when the machine has a next one (TP=1 keeps one card)."""
    if backend == "xpu" and model == "gemma31b-w4" and os.environ.get("TP", "auto") != "1" and "," not in requested:
        nxt = int(requested) + 1
        if n_gpus > nxt:
            return f"{requested},{nxt}"
    return requested


def llm_gpu_ids(plan: dict, n_gpus: int, backend: str) -> dict[str, str]:
    """For each LLM in the plan, the GPU indices it is served on, e.g. {"gemma31b-w4": "0,1"}.
    The scheduler reserves these, serve_llm.sh gets them as GPU_IDS, and the benchmarks
    charge for that many GPUs."""
    requested = gpu_ids(plan, n_gpus)["llm"]
    return {m: model_gpus(m, requested, n_gpus, backend) for m in llm_models(plan)}


def gpus_needed(plan: dict, n_gpus: int, backend: str = "cuda") -> list[int]:
    """The GPU indices the plan occupies while it runs, sorted. Empty for the demo engine,
    which needs no GPU."""
    if plan["engine"] == "demo":
        return []
    need = set()
    for ids in llm_gpu_ids(plan, n_gpus, backend).values():
        need |= {int(x) for x in ids.split(",")}
    if has_speech(plan):
        need |= {int(x) for x in gpu_ids(plan, n_gpus)["speech"].split(",")}
    return sorted(need)


def _port(base_url: str | None) -> int | None:
    """The port in a server address such as http://localhost:8001/v1, or None."""
    try:
        return urllib.parse.urlsplit(base_url or "").port
    except ValueError:
        return None


def servers_needed(plan: dict, reg: dict | None = None) -> list[str]:
    """The model servers the plan starts with scripts/serve_llm.sh, and their ports, as resources
    to reserve: "service:<name>" and "port:<n>". serve_llm.sh gives each model one service name
    and one port, so two runs that start the same model must not overlap even on different GPUs.
    Empty for the demo engine, whose mock servers take a free port each."""
    if plan["engine"] == "demo":
        return []
    reg = reg or registry.load_registry()
    out = []
    for m in llm_models(plan):
        out.append(f"service:{m}")
        port = _port(reg["models"].get(m, {}).get("base_url"))
        if port:
            out.append(f"port:{port}")
    if "tts" in plan["cells"]:
        out += [f"service:{TTS_SERVER}", f"port:{TTS_PORT}"]
    return sorted(set(out))


def estimate_minutes(plan: dict, reg: dict | None = None) -> float:
    """A rough run time in minutes: the registry's load time per LLM plus its minutes per
    workload and model for the plan's mode, times the repeats. The demo engine counts 2 minutes per repeat."""
    reg = reg or registry.load_registry()
    if plan["engine"] == "demo":
        return 2.0 * plan["repeats"]
    total = len(llm_models(plan)) * reg["llm_load_minutes"]
    for w, models in plan["cells"].items():
        total += reg["workloads"][w]["minutes"][plan["mode"]] * len(models)
    return float(total * plan["repeats"])


# ---- saved plans

def plan_path(name: str) -> Path:
    """The YAML file a plan with this name is saved as, in the plans folder."""
    return config.PLANS / f"{slug(name)}.yaml"


def list_saved() -> list[dict]:
    """Every saved plan, by file name: its validated plan, or the error when the file doesn't validate."""
    out = []
    for f in sorted(config.PLANS.glob("*.yaml")):
        try:
            out.append({"file": f.stem, "plan": normalize(yaml.safe_load(f.read_text(encoding="utf-8")))})
        except Exception as e:
            out.append({"file": f.stem, "error": str(e)})
    return out


def save(plan: dict) -> Path:
    """Write a plan to the plans folder as YAML, replacing a saved plan of the same name. Returns the file."""
    config.PLANS.mkdir(parents=True, exist_ok=True)
    p = plan_path(plan["name"])
    p.write_text(yaml.safe_dump(plan, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p
