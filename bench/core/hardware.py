"""GPU discovery, environment diagnostics and telemetry."""
from __future__ import annotations

import csv
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time


def gpu_backend() -> str:
    """xpu if xpu-smi is present, else cuda if nvidia-smi is present, else none.

    GPU_BACKEND from scripts/env.sh overrides detection.
    """
    forced = os.environ.get("GPU_BACKEND")
    if forced in ("xpu", "cuda", "none"):
        return forced
    if shutil.which("xpu-smi"):
        return "xpu"
    if shutil.which("nvidia-smi"):
        return "cuda"
    return "none"


def _csv_data_rows(text: str) -> list[list[str]]:
    rows = []
    for parts in csv.reader(io.StringIO(text)):
        parts = [p.strip() for p in parts]
        if parts and parts[0][:1].isdigit():
            rows.append(parts)
    return rows


def xpu_device_lines(*, env=None) -> list[str]:
    """GPU lines in the same shape as nvidia-smi: 'id, name, memory, driver'."""
    if not shutil.which("xpu-smi"):
        return []
    try:
        out = subprocess.run(
            ["xpu-smi", "discovery", "--dump", "1,2,8,16"],
            capture_output=True, text=True, timeout=20, env=env,
        ).stdout
    except Exception:
        out = ""
    lines = []
    for parts in _csv_data_rows(out):
        if len(parts) < 4:
            continue
        mem = parts[3].replace("MiB", "").strip()
        try:
            mem_txt = f"{float(mem):.0f} MiB"
        except ValueError:
            mem_txt = parts[3]
        lines.append(f"{parts[0]}, {parts[1]}, {mem_txt}, {parts[2]}")
    if lines:
        return lines
    try:
        raw = subprocess.run(
            ["xpu-smi", "discovery", "-j"], capture_output=True, text=True, timeout=20, env=env,
        ).stdout
        data = json.loads(raw)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    for dev in data.get("device_list") or data.get("deviceList") or []:
        lines.append(f"{dev.get('device_id', '?')}, {dev.get('device_name', 'Intel XPU')}, unknown, unknown")
    return lines


def gpu_count() -> int:
    """How many GPUs the management tool can see. 0 when it cannot tell."""
    if gpu_backend() == "xpu" and shutil.which("xpu-smi"):
        try:
            raw = subprocess.run(
                ["xpu-smi", "discovery", "-j"], capture_output=True, text=True, timeout=20,
            ).stdout
            data = json.loads(raw)
        except Exception:
            data = None
        devs = (data.get("device_list") or data.get("deviceList") or []) if isinstance(data, dict) else []
        if devs:
            return len(devs)
        try:
            out = subprocess.run(
                ["xpu-smi", "discovery"], capture_output=True, text=True, timeout=20,
            ).stdout
        except Exception:
            return 0
        return sum(1 for line in out.splitlines() if "Device Name:" in line)
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20,
            ).stdout
        except Exception:
            return 0
        return sum(1 for line in out.splitlines() if line.startswith("GPU"))
    return 0


def nvidia_package_names() -> list[str]:
    """Installed packages named nvidia-*. An XPU environment must not keep them."""
    import importlib.metadata as md

    return sorted({d.metadata["Name"] for d in md.distributions()
                   if (d.metadata.get("Name") or "").lower().startswith("nvidia")})


def torch_has_xpu() -> bool:
    """True when torch is the Intel XPU build."""
    import torch

    return bool(getattr(torch.version, "xpu", None)) or "+xpu" in torch.__version__


def check_xpu_env() -> bool:
    """True when torch is the XPU build and no CUDA packages are left behind."""
    import importlib.util

    import torch

    print("torch", torch.__version__, "xpu", getattr(torch.version, "xpu", None))
    left = nvidia_package_names()
    spec = importlib.util.find_spec("nvidia")
    if left or spec is not None:
        print("!! CUDA packages are still installed:", ", ".join(left) or getattr(spec, "origin", "nvidia"))
    return torch_has_xpu() and not left and spec is None


class GpuSampler:
    """Samples the GPU tool once a second in a background thread.

    Records utilisation, memory and power for the given GPU indices so each
    benchmark can report mean utilisation, peak memory and energy used.
    Uses xpu-smi on Intel XPU and nvidia-smi on NVIDIA.
    Silently does nothing when neither tool is present (e.g. the mock test).
    """

    FIELDS = "index,utilization.gpu,memory.used,memory.total,power.draw"

    def __init__(self, gpu_indices=None, interval_s: float = 1.0, *, physical_xpu_ids=False):
        self.gpu_indices = None if gpu_indices is None else {int(i) for i in gpu_indices}
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = None
        self.backend = gpu_backend()
        self.available = self.backend in ("xpu", "cuda")
        self._xpu_env = None
        if physical_xpu_ids:
            self._xpu_env = os.environ.copy()
            self._xpu_env.pop("ZE_AFFINITY_MASK", None)
        self._mem_total: dict[int, float] = {}
        if self.backend == "xpu":
            self._mem_total = self._xpu_memory_totals()

    def _xpu_memory_totals(self) -> dict[int, float]:
        totals = {}
        for line in xpu_device_lines(env=self._xpu_env):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                totals[int(parts[0])] = float(parts[2].replace("MiB", "").strip())
            except ValueError:
                continue
        return totals

    def _accept(self, idx: int, util: float, mem_mib: float, mem_total: float, power) -> None:
        if self.gpu_indices is not None and idx not in self.gpu_indices:
            return
        self.samples.append({
            "t": time.time(), "gpu": idx, "util": util,
            "mem_mib": mem_mib, "mem_total_mib": mem_total, "power_w": power,
        })

    def _read(self):
        if self.backend == "xpu":
            self._read_xpu()
        else:
            self._read_nvidia()

    def _read_nvidia(self):
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        for parts in _csv_data_rows(out):
            if len(parts) < 5:
                continue
            try:
                power = None if parts[4] in ("[N/A]", "N/A", "") else float(parts[4])
                self._accept(int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), power)
            except ValueError:
                continue

    def _read_xpu(self):
        # 0=engine util %, 1=power W, 18=memory used MiB. One sample, then return.
        # xpu-smi v2 dropped the short flags -m/-n. Long flags work on v2.2.
        out = subprocess.run(
            ["xpu-smi", "dump", "-d", "-1", "--metrics", "0,1,18",
             "--number", "1", "--format", "csv,nounits"],
            capture_output=True, text=True, timeout=20, env=self._xpu_env,
        ).stdout
        for parts in _csv_data_rows(out):
            if len(parts) < 5:
                continue
            try:
                idx = int(parts[1])
                power = None if parts[3] in ("", "N/A") else float(parts[3])
                self._accept(idx, float(parts[2]), float(parts[4]), self._mem_total.get(idx, 0.0), power)
            except ValueError:
                continue

    def _loop(self):
        while not self._stop.is_set():
            try:
                self._read()
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self):
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self

    def window(self, t0: float, t1: float) -> dict:
        """Aggregate samples between t0 and t1 (epoch seconds)."""
        s = [x for x in self.samples if t0 <= x["t"] <= t1]
        if not s:
            return {"available": self.available, "n": 0}
        gpus = sorted({x["gpu"] for x in s})
        per_gpu = {}
        total_energy_j = 0.0
        for g in gpus:
            gs = [x for x in s if x["gpu"] == g]
            powers = [x["power_w"] for x in gs if x["power_w"] is not None]
            mean_p = sum(powers) / len(powers) if powers else None
            if mean_p is not None:
                total_energy_j += mean_p * (t1 - t0)
            per_gpu[str(g)] = {
                "util_mean": sum(x["util"] for x in gs) / len(gs),
                "mem_peak_mib": max(x["mem_mib"] for x in gs),
                "mem_total_mib": gs[0]["mem_total_mib"],
                "power_mean_w": mean_p,
            }
        return {"available": True, "n": len(s), "per_gpu": per_gpu,
                "energy_j": total_energy_j, "seconds": t1 - t0}


def machine_info() -> dict:
    info = {"host": platform.node(), "python": platform.python_version(), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "machine_type": os.environ.get("TF_MACHINE") or None}
    backend = gpu_backend()
    if backend == "xpu":
        info["gpus"] = xpu_device_lines()
    elif backend == "cuda":
        try:
            info["gpus"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        except Exception:
            pass
    return info


def gpu_names(machine: dict) -> list[str]:
    """GPU model names from machine_info()["gpus"] lines like '0, NVIDIA A100-PCIE-40GB, 40960 MiB, 595.71.05'."""
    names = []
    for line in (machine or {}).get("gpus", []):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[1] not in names:
            names.append(parts[1])
    return names


def _main(argv: list[str]) -> int:
    """Command line entry for the shell scripts, so they do not embed Python."""
    cmd = argv[0] if argv else ""
    if cmd == "gpu-count":
        print(gpu_count())
        return 0
    if cmd == "nvidia-packages":
        print(" ".join(nvidia_package_names()))
        return 0
    if cmd == "has-xpu-torch":
        return 0 if torch_has_xpu() else 1
    if cmd == "check-xpu":
        return 0 if check_xpu_env() else 1
    print(f"usage: python -m bench.core.hardware {{gpu-count|nvidia-packages|has-xpu-torch|check-xpu}}",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
