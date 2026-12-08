"""Machine check (roadmap 1.7 + Hardware tiers): GPUs, driver, disk, platform,
the hardware tier, and whether each first-run step has been done.

A tier is defined by what the GPU supports (its CUDA compute capability), not by
its name, so a card we haven't seen still lands in a tier. The name is only a
fallback when the capability can't be read.

NVIDIA (CUDA, nvidia-smi) and Intel (XPU, xpu-smi) machines are both recognised. Which
one a machine is comes from bench/common.py, the same check the benchmark scripts use.
The tiers are defined for CUDA GPUs, so an Intel GPU is tier 0 (any GPU) for now."""
from __future__ import annotations

import fnmatch
import os
import platform
import re
import shutil
import subprocess

from . import config, registry
import common  # noqa: E402  (bench/common.py: importing config puts bench/ on sys.path)
from ocr_workload import IMG_EXT as PAGE_EXT  # noqa: E402  page types the OCR benchmark reads

TIERS = {
    0: "Tier 0: any GPU",
    1: "Tier 1: A100",
    2: "Tier 2: H100",
    3: "Tier 3: H200 / Blackwell",
}
DISK_NEEDED_GB = 150


def tier_from_capability(major: int, minor: int, mem_gb: float) -> int:
    """The hardware tier (0 to 3, see TIERS) from a GPU's CUDA compute capability and memory."""
    if major >= 10:                      # Blackwell
        return 3
    if (major, minor) >= (8, 9):         # Ada (8.9), Hopper (9.0): FP8 compute
        return 3 if (major == 9 and mem_gb > 100) else 2     # H200 = Hopper with 141 GB
    if major == 8:                       # Ampere
        return 1
    return 0


def tier_from_name(name: str, mem_gb: float) -> int:
    """The hardware tier guessed from the GPU's name: the fallback when its compute
    capability can't be read."""
    n = name.upper()
    if re.search(r"H200|B100|B200|GB200|RTX 50|RTX PRO 6000 BLACKWELL", n):
        return 3
    if re.search(r"H100|L40|L4\b|RTX 40|RTX \d000 ADA|ADA", n):
        return 2
    if re.search(r"A100|A40|A30|A10|A16|RTX 30|RTX A\d000", n):
        return 1
    return 0


def this_machine(spec: dict) -> str | None:
    """The machine key this app's runs are priced as: one app drives one server.
    BENCH_MACHINE, else the spec.yaml machine whose `hosts` match this hostname, else default_machine."""
    if config.MACHINE:
        return config.MACHINE
    host = platform.node().lower()
    for k, m in (spec.get("machines") or {}).items():
        if any(fnmatch.fnmatch(host, g.lower()) for g in (m.get("hosts") or [])):
            return k
    return spec.get("default_machine")


def _run_command(cmd, timeout=15):
    """Run a command and return what it printed; an empty string if it fails or times out."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def gpu_backend() -> str:
    """Which GPU stack this machine has: "cuda" (NVIDIA), "xpu" (Intel) or "none".
    Uses bench/common.py's detection when it has one, so the app and the benchmark scripts
    agree (GPU_BACKEND from scripts/env.sh overrides it there)."""
    detect = getattr(common, "gpu_backend", None)
    if detect:
        return detect()
    return "cuda" if shutil.which("nvidia-smi") else "none"


def detect_gpus() -> list[dict]:
    """The GPUs on this machine, one dict per GPU, whichever vendor's tools are installed."""
    backend = gpu_backend()
    if backend == "xpu":
        return _intel_gpus()
    if backend == "cuda" and shutil.which("nvidia-smi"):
        return _nvidia_gpus()
    return []


def _cuda_compute_capabilities() -> dict[int, tuple[int, int]]:
    """GPU index -> CUDA compute capability (major, minor), read with the torch in the vLLM
    environment (the app's own environment has no torch). Empty until that environment exists."""
    capabilities = {}
    python = config.VENVS / "vllm" / "bin" / "python"
    if not python.exists():
        return capabilities
    script = "import torch\nfor i in range(torch.cuda.device_count()): print(i, *torch.cuda.get_device_capability(i))"
    for line in _run_command([str(python), "-c", script], 60).splitlines():
        parts = line.split()
        if len(parts) == 3 and all(x.isdigit() for x in parts):
            capabilities[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return capabilities


def _nvidia_gpus() -> list[dict]:
    """NVIDIA GPUs from nvidia-smi, each with its hardware tier."""
    fields = "index,name,memory.total,memory.used,driver_version,utilization.gpu"
    out = _run_command(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
    capabilities = _cuda_compute_capabilities()
    found = []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6 or not p[0].isdigit():
            continue
        idx, mem = int(p[0]), float(p[2]) / 1024
        cap = capabilities.get(idx)
        found.append({
            "index": idx,
            "name": p[1],
            "backend": "cuda",
            "memory_gb": round(mem, 1),
            "memory_used_gb": round(float(p[3] or 0) / 1024, 1),
            "driver": p[4],
            "util": p[5],
            "compute_capability": f"{cap[0]}.{cap[1]}" if cap else None,
            "tier": tier_from_capability(*cap, mem) if cap else tier_from_name(p[1], mem),
            "tier_source": "compute capability" if cap else "GPU name (capability not readable yet)",
        })
    return found


def _intel_gpus() -> list[dict]:
    """Intel XPU GPUs from xpu-smi, through bench/common.py's xpu_device_lines(), whose lines
    are 'id, name, memory, driver'. Memory in use, utilization and a tier above 0 are not reported."""
    device_lines = getattr(common, "xpu_device_lines", None)
    found = []
    for line in (device_lines() if device_lines else []):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 4:
            continue
        try:
            memory_gb = round(float(p[2].replace("MiB", "").strip()) / 1024, 1)
        except ValueError:
            memory_gb = None
        found.append({
            "index": int(p[0]) if p[0].isdigit() else len(found),
            "name": p[1],
            "backend": "xpu",
            "memory_gb": memory_gb,
            "memory_used_gb": None,
            "driver": None if p[3] == "unknown" else p[3],
            "util": None,
            "compute_capability": None,
            "tier": 0,
            "tier_source": "Intel XPU (tiers are defined for CUDA GPUs)",
        })
    return found


def _gpu_label(gpu: dict) -> str:
    """One GPU as short text for the first-run steps, e.g. '0: NVIDIA A100-PCIE-40GB 40 GB'."""
    memory = f" {gpu['memory_gb']:.0f} GB" if gpu.get("memory_gb") is not None else ""
    return f"{gpu['index']}: {gpu['name']}{memory}"


def _weights_detail(model: dict) -> str:
    """'ok', or 'missing' with the repo that is absent when it is not the model's own
    (for example the TTS audio decoder)."""
    if model["downloaded"]:
        return "ok"
    missing = model.get("missing_repos") or []
    if not missing or model.get("repo") in missing:
        return "missing"
    return "missing " + ", ".join(missing)


def _has_page_image() -> bool:
    """True when pages/ holds an image the OCR benchmark can read."""
    pages = config.INPUTS / "pages"
    if not pages.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in PAGE_EXT for p in pages.iterdir())


def _input_detail(audio_ok: bool, pages_ok: bool, sharegpt_ok: bool) -> str:
    """Which workload is still missing an input. Empty when the step is done."""
    needs = []
    if not audio_ok:
        needs.append("ASR needs audio/manifest.tsv")
    if not pages_ok:
        needs.append("OCR needs a page image in pages/")
    if not sharegpt_ok:
        needs.append("Chatbot needs datasets/ShareGPT_V3_unfiltered_cleaned_split.json")
    return "; ".join(needs) if needs else str(config.INPUTS)


def check_machine() -> dict:
    """The whole machine check for the Machine screen: the GPUs and their tier, disk,
    platform, and whether each first-run step is done."""
    g = detect_gpus()
    tier = min((x["tier"] for x in g), default=0)
    disk_path = config.DATA_ROOT if config.DATA_ROOT.exists() else config.ROOT
    du = shutil.disk_usage(disk_path)
    free_gb = du.free / 2 ** 30
    reg = registry.load_registry()
    hf_login = (config.HF_HOME / "token").exists() or bool(os.environ.get("HF_TOKEN"))
    sharegpt = config.INPUTS / "datasets" / "ShareGPT_V3_unfiltered_cleaned_split.json"
    audio_ok = (config.INPUTS / "audio" / "manifest.tsv").is_file()
    pages_ok = _has_page_image()
    sharegpt_ok = sharegpt.is_file()
    plat = "kubernetes" if os.environ.get("KUBERNETES_SERVICE_HOST") else ("docker" if shutil.which("docker") else "bare metal")
    steps = [
        {"key": "gpus", "label": "GPUs visible", "ok": bool(g),
         "detail": ", ".join(_gpu_label(x) for x in g) or "nvidia-smi / xpu-smi not found: real benchmarks can't run here"},
        {"key": "disk", "label": f"{DISK_NEEDED_GB} GB free disk", "ok": free_gb >= DISK_NEEDED_GB,
         "detail": f"{free_gb:,.0f} GB free at {disk_path}"},
        {"key": "envs", "label": "Python environments (setup step 1)", "ok": (config.VENVS / "vllm" / "bin" / "vllm").exists(),
         "detail": str(config.VENVS / "vllm"), "job": "prep_machine"},
        {"key": "hf", "label": "Hugging Face login", "ok": hf_login,
         "detail": "token found" if hf_login else "no token under $HF_HOME: gated models (Gemma, Bodhan) can't be downloaded"},
        {"key": "models", "label": "Model weights (setup step 2)",
         "ok": all(m["downloaded"] for m in reg["models"].values()),
         "detail": ", ".join(f"{k}: {_weights_detail(m)}" for k, m in reg["models"].items()), "job": "download_models"},
        {"key": "bodhan", "label": "ASR / TTS / OCR environments (setup step 3)",
         "ok": all((config.VENVS / e / "bin" / "python").exists() for e in ("asr", "tts", "ocr")),
         "detail": str(config.VENVS), "job": "setup_bodhan"},
        {"key": "inputs", "label": "Benchmark inputs (recordings, pages, ShareGPT)",
         "ok": audio_ok and pages_ok and sharegpt_ok,
         "detail": _input_detail(audio_ok, pages_ok, sharegpt_ok), "job": "prep_inputs"},
    ]
    return {"host": platform.node(), "os": f"{platform.system()} {platform.release()}", "platform": plat,
            "gpus": g, "gpu_count": len(g), "gpu_backend": gpu_backend(), "tier": tier, "tier_label": TIERS[tier],
            "driver": g[0]["driver"] if g else None, "disk_free_gb": round(free_gb, 1), "data_root": str(config.DATA_ROOT), "disk_path": str(disk_path),
            "data_root_exists": config.DATA_ROOT.exists(),
            "steps": steps, "ready": all(s["ok"] for s in steps)}
