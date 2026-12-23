#!/usr/bin/env python3
"""Run a saved run plan: the same steps as scripts/run_all.sh, chosen by a plan
file instead of environment flags. The web app starts this as a background job;
it works the same from the command line:

    source scripts/env.sh
    python -m app.plan_run plans/quick.yaml                  # results in results/<machine>-<date-time>/
    python -m app.plan_run plans/quick.yaml --engine demo    # no GPU: mock server + fixtures, numbers are not real

It keeps the bench package as the engine. It writes run.json in the run folder (the
plan, the setup needed to repeat the run, and live step progress), then the
usual report.html / report.md / report.json.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid
import urllib.request
from pathlib import Path

import yaml

from bench.execution.options import arguments

from . import config, machine, registry
from . import plan as planmod

ROOT = config.ROOT


class Cancelled(Exception):
    pass


def _on_term(signum, frame):
    """Signal handler for SIGTERM and SIGINT: raise Cancelled so the run stops its servers and ends cleanly.
    Only the first signal does: later ones (a second cancel) are ignored so they can't cut the clean-up short."""
    hold_signals()
    raise Cancelled()


def hold_signals():
    """Ignore SIGTERM and SIGINT from now on: the run is cancelled already, or cleaning up."""
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError):      # not the main thread, where no handler was installed
            signal.signal(sig, signal.SIG_IGN)


def now() -> str:
    """The local time now, as 'YYYY-MM-DD HH:MM:SS'."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sh(cmd, timeout=30) -> str:
    """Run a command in the repo root and return what it printed; an empty string if it can't run or times out."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT).stdout.strip()
    except Exception:
        return ""


def model_revision(repo: str) -> str | None:
    """The revision of a model repo in the Hugging Face cache: the name of its newest
    snapshot folder. None when the model isn't downloaded."""
    snaps = sorted((config.HF_HOME / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots").glob("*/"),
                   key=lambda d: d.stat().st_mtime)
    return snaps[-1].name if snaps else None


class Runner:
    def __init__(self, plan: dict, out: Path):
        """Prepare one run of a validated plan into the run folder `out`: load the registry, build the
        environment for the scripts, detect the GPUs, pick the GPU indices (each LLM's own, which can be
        two cards on Intel, and the speech GPU) and the Python that runs the benchmarks (the app's own
        for the demo engine), and record the setup."""
        self.plan, self.out = plan, out
        self.reg = registry.load_registry()
        self.demo = plan["engine"] == "demo"
        self.env = config.script_env()
        self.env["BENCH_RUN_ID"] = out.name
        self.env["BENCH_SERVING"] = json.dumps(plan["serving"])
        if self.demo:
            self.env["BENCH_INPUT_ORIGIN"] = "demo"
        self.env["HF_HUB_OFFLINE"] = "1"            # everything is pre-downloaded; never wait on the network
        if plan.get("machine"):
            self.env["TF_MACHINE"] = plan["machine"]
            os.environ["TF_MACHINE"] = plan["machine"]
        self.gpus = machine.detect_gpus()
        self.backend = machine.gpu_backend()
        self.ids = planmod.gpu_ids(plan, len(self.gpus))
        self.llm_ids = planmod.llm_gpu_ids(plan, len(self.gpus), self.backend)   # model -> "0" or "0,1"
        py = config.VENVS / "bench" / "bin" / "python"
        self.py = str(py)
        if self.demo:
            self.py = sys.executable
        self.children: list[subprocess.Popen] = []
        self.owned: list[str] = []                       # model servers this run started and hasn't stopped
        self.mocks: dict[str, subprocess.Popen] = {}     # demo engine: the mock server standing in for each
        self.base: dict[str, str | None] = {}            # model -> base URL override from serve() (demo)
        self.steps: list[dict] = []
        self.state = "running"
        self.started = now()
        self.setup = self._setup()

    # ---------------------------------------------------------------- run.json

    def _setup(self) -> dict:
        """Everything needed to repeat this run (roadmap 1.5)."""
        p = self.plan
        vpy = config.VENVS / "vllm" / "bin" / "python"
        models = {}
        for names in p["cells"].values():
            for m in names:
                repo = self.reg["models"][m].get("repo")
                models[m] = {"repo": repo, "revision": None if self.demo or not repo else model_revision(repo)}
        tier = min((g["tier"] for g in self.gpus), default=0)
        llm_used = sorted({int(x) for ids in self.llm_ids.values() for x in ids.split(",")})
        return {
            "code_version": sh(["git", "rev-parse", "--short", "HEAD"]) or None,
            "code_dirty": bool(sh(["git", "status", "--porcelain", "--untracked-files=no"])),
            "engine": "demo (mock server + fixtures)" if self.demo else "vLLM",
            "engine_version": None if self.demo or not vpy.exists() else
                sh([str(vpy), "-c", "import importlib.metadata as m; print(m.version('vllm'))"], 60) or None,
            "models": models, "serving": p["serving"], "profile": p["profile"], "compaction": p["compaction"], "judge": p.get("judge", False),
            "profile_settings": self.reg["profiles"].get(p["profile"]),
            "gpu_ids": {**self.ids, "llm": ",".join(map(str, llm_used)) or self.ids["llm"]}, "llm_gpu_ids": self.llm_ids,
            "gpus": self.gpus, "driver": self.gpus[0]["driver"] if self.gpus else None,
            "tier": tier, "tier_label": machine.TIERS[tier], "host": socket.gethostname(),
        }

    def save(self):
        """Write run.json in the run folder: the plan, state, start and end times, setup and steps.
        It is written to a temporary file and then renamed, so a reader never sees half a file."""
        doc = {"schema_version": 2, "id": self.out.name, "plan": self.plan, "state": self.state, "started": self.started,
               "ended": now() if self.state != "running" else None, "setup": self.setup, "steps": self.steps}
        tmp = self.out / "run.json.tmp"
        tmp.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.out / "run.json")

    def add_step(self, key: str, label: str):
        """Add a step to the progress list, in the pending state."""
        self.steps.append({"key": key, "label": label, "state": "pending"})

    @contextlib.contextmanager
    def step(self, key: str):
        """Context manager around one step: marks it running, then done, failed or cancelled, and
        saves run.json at both ends. A failure is recorded and printed but not raised, so the
        rest of the run goes on; a cancel is raised again."""
        s = next(x for x in self.steps if x["key"] == key)
        s.update(state="running", started=now())
        self.save()
        print(f"\n== {s['label']}", flush=True)
        try:
            yield s
            if s["state"] == "running":
                s["state"] = "done"
        except Cancelled:
            s["state"] = "cancelled"
            raise
        except Exception as e:
            s.update(state="failed", error=f"{type(e).__name__}: {e}")
            print(f"!! {s['label']} failed: {e}", flush=True)
        finally:
            s["ended"] = now()
            self.save()

    # ---------------------------------------------------------------- processes

    def run(self, cmd: list[str], log: Path | None = None, env: dict | None = None) -> int:
        """Run one command, streaming its output to our stdout (the job log) and to `log`. `env` adds
        to the scripts' environment; a variable set to None there is removed."""
        full = {k: v for k, v in {**self.env, **(env or {})}.items() if v is not None}
        proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=full,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        self.children.append(proc)
        f = open(log, "a", encoding="utf-8") if log else None
        try:
            for line in proc.stdout:
                sys.stdout.write("   " + line)
                sys.stdout.flush()
                if f:
                    f.write(line)
                    f.flush()
            return proc.wait()
        finally:
            if f:
                f.close()
            if proc.poll() is None:
                proc.terminate()
            self.children.remove(proc)

    def must(self, cmd, log=None, env=None):
        """Run one command like run(), and raise RuntimeError if it exits with a non-zero code."""
        rc = self.run(cmd, log, env)
        if rc != 0:
            raise RuntimeError(f"exit code {rc}" + (f"; see {log.name}" if log else ""))

    def levels(self, workload: str) -> list[int] | None:
        """The load levels the plan sets for a workload; None when it leaves the mode's defaults."""
        return self.plan["levels"].get(workload)

    # ---------------------------------------------------------------- model servers

    def serve(self, name: str, gpu_ids: str) -> str | None:
        """Start a model server on these GPUs. The run records that it owns the server before starting
        it, so a cancel during start-up still stops it. Returns a base URL override (demo: a mock
        server on a free port) or None (the model's own port)."""
        if name not in self.owned:
            self.owned.append(name)
        if self.demo:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            self.mocks[name] = subprocess.Popen([sys.executable, "tests/mock_openai_server.py", "--port", str(port)], cwd=ROOT,
                                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(50):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1)
                    return f"http://127.0.0.1:{port}/v1"
                except Exception:
                    time.sleep(0.2)
            raise RuntimeError("the mock server didn't start")
        sv = self.plan["serving"]
        self.must(["scripts/serve_llm.sh", name], env={
            "GPU_IDS": gpu_ids, "MAX_SEQS": str(sv["max_seqs"]), "KV_FP8": "1" if sv["kv_fp8"] else "0",
            "PREFIX_CACHE": "1" if sv["prefix_cache"] else "0", "MAX_MODEL_LEN": str(sv["max_model_len"])})
        return None

    def stop(self, name: str):
        """Stop a model server this run started: the mock server for the demo engine, otherwise through
        scripts/serve_llm.sh stop <name>. A server this run didn't start (another run's) is left alone.
        The stop command runs in its own session, so a signal to this run's process group can't cut it
        short, and the server stays on the owned list until the command has finished."""
        if name not in self.owned:
            return
        if self.demo:
            m = self.mocks.pop(name, None)
            if m and m.poll() is None:
                m.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    m.wait(10)
        elif (ROOT / "scripts" / "serve_llm.sh").exists() and shutil.which("bash"):
            subprocess.run(["scripts/serve_llm.sh", "stop", name], cwd=ROOT, env=self.env, start_new_session=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.owned.remove(name)

    def stop_owned(self):
        """Stop every model server this run started and hasn't stopped yet, newest first."""
        for name in reversed(list(self.owned)):
            self.stop(name)

    # ---------------------------------------------------------------- one pass over the plan

    def pass_steps(self, tag: str) -> list[dict]:
        """One pass over the plan as an ordered list: the one place that says what runs, in what order and
        when a step is skipped. plan_steps() shows it as progress and one_pass() runs it. Each entry has
        `key`, `label`, `run(R)` (the work, writing into folder R) and `needs` (checked just before the
        step; when it says no, the step is marked skipped). An entry without a key is housekeeping between
        steps, such as stopping a model server, and isn't shown. `tag` prefixes each key ('' for a single
        run, 'rep1/' and so on for repeats)."""
        p, w, models = self.plan, self.reg["workloads"], self.reg["models"]
        steps = []

        def add(key, label, run, needs=None):
            """Append one entry; key None = housekeeping, not shown as a step."""
            steps.append({"key": f"{tag}{key}" if key else None, "label": label, "run": run, "needs": needs})

        for m in planmod.llm_models(p):
            name = models[m]["name"]
            served = functools.partial(self.step_done, f"{tag}serve:{m}")     # benchmarks need the server up
            add(f"serve:{m}", f"Load {name}", functools.partial(self.load_model, m))
            if m in p["cells"].get("socratic", []):
                add(f"socratic:{m}", f"{w['socratic']['label']}: {name}", functools.partial(self.socratic, m), served)
                if p.get("judge") and self.demo:
                    add(None, "Tutor judge (not on the demo engine)",
                        lambda R: print("   demo engine: the tutor judge needs a real judge model, so it is not run", flush=True))
                elif p.get("judge"):          # while the tutor model is still being served
                    add(f"judge:{m}", f"Tutor judge: {name}", functools.partial(self.judge, m), served)
            if m in p["cells"].get("chatbot_sharegpt", []):
                add(f"chatbot_sharegpt:{m}", f"{w['chatbot_sharegpt']['label']}: {name}", functools.partial(self.sharegpt, m), served)
            add(None, f"Stop {name}", functools.partial(lambda m, R: self.stop(m), m))
        if "tts" in p["cells"]:
            add("tts_hf", "TTS, one stream end to end", self.tts_hf)
        if "asr" in p["cells"]:
            add("asr", "ASR", self.asr)
        if "ocr" in p["cells"]:
            add("ocr", "OCR", self.ocr)
        if "tts" in p["cells"]:
            add("tts_vllm", "TTS, batched on vLLM", self.tts_vllm)
        add(None, "Stop the model servers this run started", lambda R: self.stop_owned())
        add("report", "Cost report", self.report)
        return steps

    def plan_steps(self, tag: str):
        """Add the steps of one pass over the plan to the progress list (see pass_steps)."""
        for st in self.pass_steps(tag):
            if st["key"]:
                self.add_step(st["key"], st["label"])

    def one_pass(self, R: Path, tag: str):
        """Run the plan once, writing results and logs to folder R, in the order pass_steps() lists:
        each LLM is served and benchmarked in turn, then TTS, ASR and OCR run on the speech GPU,
        then the cost report is built. A benchmark whose model server didn't start is marked skipped."""
        R.mkdir(parents=True, exist_ok=True)
        for st in self.pass_steps(tag):
            if not st["key"]:
                st["run"](R)
                continue
            with self.step(st["key"]) as s:
                if st["needs"] and not st["needs"]():
                    s["state"] = "skipped"
                else:
                    st["run"](R)

    def step_done(self, key: str) -> bool:
        """True when the step with this key finished without an error."""
        return any(s["key"] == key and s["state"] == "done" for s in self.steps)

    # ---------------------------------------------------------------- the steps

    def load_model(self, m: str, R: Path):
        """Serve one LLM on its GPUs. Fails when its weights aren't downloaded."""
        repo = self.reg["models"][m]["repo"]
        if not self.demo and not registry.have_weights(repo):
            raise RuntimeError(f"{repo} is not downloaded (run the model download on the Machine page)")
        self.base[m] = self.serve(m, self.llm_ids[m])

    def workload_module(self, workload: str) -> str:
        return self.reg["workloads"][workload]["module"]

    def llm_args(self, m: str) -> list:
        """Arguments every LLM benchmark gets: the GPUs the model is served on, to sample and to charge
        for (--gpu-count, as scripts/run_all.sh passes it), and the demo engine's mock server address."""
        ids = self.llm_ids[m]
        base = self.base.get(m)
        return ["--gpus", ids, "--gpu-count", str(len(ids.split(","))), *(["--base-url", base] if base else [])]

    def socratic(self, m: str, R: Path):
        """The Socratic tutor sessions benchmark on one LLM."""
        p, lv, csv = self.plan, self.levels("socratic"), _csv
        if self.demo:   # the shape tests/test_end_to_end.sh uses
            args = ["--concurrency", csv(lv or [2, 8]), "--duration", "25", "--warmup-turns", "2", "--grace", "60",
                    "--turn-output-tokens", "80", "--think-time", "0"]
        else:
            args = arguments(self.plan["mode"], "socratic", lv)
        if not p["compaction"]:
            args.append("--no-compaction")
        self.must([self.py, "-m", self.workload_module("socratic"), "--target", m, "--profile", p["profile"], *self.llm_args(m),
                   *args, "--out", R / f"socratic_{m}.json"], R / f"socratic_{m}.log")

    def judge(self, m: str, R: Path):
        """The tutor judge on one LLM's replies, while that model is still being served."""
        self.must([self.py, "-m", "bench.workloads.llm.judge", "--target", m, "--out", R / f"tutor_judge_{m}.json"], R / f"tutor_judge_{m}.log")

    def sharegpt(self, m: str, R: Path):
        """The public ShareGPT chatbot benchmark on one LLM (the demo engine uses a fake vLLM client)."""
        lv, csv = self.levels("chatbot_sharegpt"), _csv
        if self.demo:
            tmp = R / "_demo"
            (tmp / "tok").mkdir(parents=True, exist_ok=True)
            (tmp / "sharegpt.json").write_text('[{"conversations":[]}]')
            self.must([self.py, "-m", self.workload_module("chatbot_sharegpt"), "--target", m, "--dataset", "sharegpt",
                       "--dataset-path", tmp / "sharegpt.json", "--tokenizer", tmp / "tok",
                       "--vllm", f"{sys.executable} tests/fake_vllm.py", *(["--concurrency", csv(lv)] if lv else []),
                       *self.llm_args(m), "--out", R / f"public_{m}_sharegpt.json"], R / f"public_{m}_sharegpt.log")
            shutil.rmtree(tmp, ignore_errors=True)
            return
        sharegpt = config.INPUTS / "datasets" / "ShareGPT_V3_unfiltered_cleaned_split.json"
        if not sharegpt.exists() or not sharegpt.stat().st_size:
            raise RuntimeError(f"ShareGPT isn't in {sharegpt.parent} (run the model download on the Machine page)")
        args = arguments(self.plan["mode"], "chatbot_sharegpt", lv)
        self.must([self.py, "-m", self.workload_module("chatbot_sharegpt"), "--target", m, "--dataset", "sharegpt", *self.llm_args(m),
                   *args, "--out", R / f"public_{m}_sharegpt.json"], R / f"public_{m}_sharegpt.log")

    def speech_gpu(self) -> str:
        """The GPU that TTS, ASR and OCR run on."""
        return self.ids["speech"].split(",")[0]

    def device_env(self, gpu: str) -> dict:
        """Environment that shows a speech or OCR benchmark only its GPU, as scripts/run_all.sh does:
        ZE_AFFINITY_MASK on Intel, CUDA_VISIBLE_DEVICES on NVIDIA, with the other one removed."""
        if self.backend == "xpu":
            return {"ZE_AFFINITY_MASK": gpu, "CUDA_VISIBLE_DEVICES": None}
        return {"CUDA_VISIBLE_DEVICES": gpu, "ZE_AFFINITY_MASK": None}

    @staticmethod
    def venv(name: str) -> str:
        """The Python of one of the benchmark environments (tts, asr, ocr)."""
        return str(config.VENVS / name / "bin" / "python")

    def tts_hf(self, R: Path):
        """TTS, one stream end to end, on the speech GPU."""
        if self.demo:
            return self.fixture("tts_hf.json", R)
        G = self.speech_gpu()
        self.must([self.venv("tts"), "-m", self.workload_module("tts"), "--mode", "hf", "--gpu", G, "--save-wav-dir", config.INPUTS / "tts_wavs",
                   "--out", R / "tts_hf.json"], R / "tts_hf.log", self.device_env(G))

    def asr(self, R: Path):
        """ASR on the speech GPU, with the NeMo backend and then the hf one if NeMo fails."""
        if self.demo:
            return self.fixture("asr.json", R)
        G, inputs = self.speech_gpu(), config.INPUTS
        manifest = inputs / "audio" / "manifest.tsv"
        if not (manifest.exists() and manifest.stat().st_size):
            manifest = inputs / "tts_wavs" / "manifest.tsv"     # audio the TTS benchmark generated
        cmd = [self.venv("asr"), "-m", self.workload_module("asr"), "--manifest", manifest, "--work-dir", inputs / "asr_utts", "--gpu", G,
               "--out", R / "asr.json"]
        if self.run(cmd, R / "asr.log", self.device_env(G)) != 0:
            if (R / "asr.json").exists():
                raise RuntimeError("ASR failed after saving asr.json. Preserved the result. See asr.log")
            print("   NeMo backend failed; retrying with the hf backend", flush=True)
            self.must(cmd + ["--backend", "hf"], R / "asr.log", self.device_env(G))

    def ocr(self, R: Path):
        """OCR on the speech GPU (placeholder pages when no real ones are there)."""
        if self.demo:
            return self.fixture("ocr.json", R)
        G, pages, lv = self.speech_gpu(), config.INPUTS / "pages", self.levels("ocr")
        if not pages.exists() or not any(pages.iterdir()):
            print(f"!! no real pages in {pages}; using placeholder pages (numbers will be optimistic)", flush=True)
            self.must([self.venv("ocr"), "-m", "bench.workloads.ocr.placeholders", "--pages-dir", pages, "--n", "12"], R / "ocr.log", self.device_env(G))
        args = arguments(self.plan["mode"], "ocr", lv)
        self.must([self.venv("ocr"), "-m", self.workload_module("ocr"), "--pages-dir", pages, "--gpu", G, *args, "--out", R / "ocr.json"],
                  R / "ocr.log", self.device_env(G))

    def tts_vllm(self, R: Path):
        """TTS batched on vLLM: serve Indic-Speak on the speech GPU, benchmark it, stop it."""
        G, lv = self.speech_gpu(), self.levels("tts")
        base = self.serve(planmod.TTS_SERVER, G)
        try:
            if self.demo:
                args = ["--base-url", base, "--concurrency", _csv(lv or [1, 4]), "--duration", "10", "--warmup", "2", "--max-tokens", "100"]
            else:
                args = arguments(self.plan["mode"], "tts", lv)
            self.must([self.py, "-m", self.workload_module("tts"), "--mode", "vllm", "--gpu", G, *args, "--out", R / "tts_vllm.json"],
                      R / "tts_vllm.log")
        finally:
            self.stop(planmod.TTS_SERVER)

    def report(self, R: Path):
        """Build the cost report from the results in R."""
        p = self.plan
        price = ["--usd-per-gpu-hour", str(p["usd_per_gpu_hour"])] if p.get("usd_per_gpu_hour") is not None else []
        rc = self.run([self.py, "-m", "bench.reporting.cost", "--results", R, *price], R / "report.log")
        if rc != 0 or not (R / "report.json").exists():
            raise RuntimeError("the cost report failed; see report.log")

    def fixture(self, name: str, R: Path):
        """Demo engine: a stored result from a real cn14 run stands in for the GPU benchmark."""
        from bench.core.hardware import machine_info
        d = json.loads((ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8"))
        d["machine"] = machine_info()
        d["demo_fixture"] = True
        (R / name).write_text(json.dumps(d, indent=2), encoding="utf-8")
        print(f"   demo engine: copied the stored result tests/fixtures/{name}", flush=True)

    # ---------------------------------------------------------------- whole run

    def execute(self) -> int:
        """Run the whole plan: list the steps, do one pass per repeat (reporting the middle one when
        there are several), always stop the model servers it started, and save the final state (done, partial,
        failed or cancelled) in run.json. Returns the exit code: 0 for done or partial, else 1."""
        if not self.demo:
            try:
                self.must([self.py, "-m", "bench.evidence.preflight"])
            except (OSError, RuntimeError) as exc:
                self.state = "failed"
                self.save()
                print(f"Benchmark environment unavailable ({exc}). Run scripts/00_prep_machine.sh", flush=True)
                return 1
        n = self.plan["repeats"]
        tags = [""] if n == 1 else [f"rep{i}/" for i in range(1, n + 1)]
        for i, t in enumerate(tags):
            before = len(self.steps)
            self.plan_steps(t)
            if n > 1:
                for s in self.steps[before:]:
                    s["label"] = f"Repeat {i + 1}/{n}: {s['label']}"
        self.save()
        try:
            for t in tags:
                self.one_pass(self.out / t.rstrip("/") if t else self.out, t)
            if n > 1:
                self.pick_middle(tags)
        except Cancelled:
            print("\n== cancelled; stopping the model servers this run started", flush=True)
            self.state = "cancelled"
        finally:
            hold_signals()                 # a second cancel must not cut the clean-up short
            for c in list(self.children):
                if c.poll() is None:
                    c.terminate()
            self.stop_owned()              # only this run's: another run may be using the GPUs next to it
        if self.state != "cancelled":
            report = (self.out / "report.json").exists()
            bad = [s for s in self.steps if s["state"] in ("failed", "skipped")]
            self.state = "failed" if not report else ("partial" if bad else "done")
        for s in self.steps:
            if s["state"] in ("pending", "running"):
                s["state"] = "cancelled" if self.state == "cancelled" else "skipped"
        self.save()
        if (self.out / "report.html").exists():
            print(f"\nReport: {self.out / 'report.html'}")
        print(f"All raw results and logs: {self.out}  (state: {self.state})", flush=True)
        return 0 if self.state in ("done", "partial") else 1

    def pick_middle(self, tags: list[str]):
        """Three repeats, report the middle one (by $/student-month), as the Master Plan specifies."""
        reps = []
        for t in tags:
            d = self.out / t.rstrip("/")
            try:
                total = json.loads((d / "report.json").read_text(encoding="utf-8"))["total_usd_month_at_util"]
            except Exception:
                total = None
            reps.append({"dir": d.name, "total_usd_month_at_util": total})
        # A total of 0 is a result (a plan with nothing in the cost total, such as ShareGPT only); None isn't.
        ok = sorted((r for r in reps if r["total_usd_month_at_util"] is not None), key=lambda r: r["total_usd_month_at_util"])
        if not ok:
            return
        mid = ok[(len(ok) - 1) // 2]
        for f in (self.out / mid["dir"]).iterdir():
            if f.is_file():
                shutil.copy2(f, self.out / f.name)
        (self.out / "repeats.json").write_text(json.dumps({"repeats": reps, "reported": mid["dir"],
                                                           "rule": "middle result by $/student-month at the planning utilization"}, indent=1))
        print(f"\n== {len(ok)} repeats finished; reporting the middle one ({mid['dir']})", flush=True)


def _csv(xs) -> str:
    """Load levels as the benchmarks take them: 2,8,16."""
    return ",".join(str(x) for x in xs)


def main(argv=None) -> int:
    """Command-line entry: read and validate the plan file (with any --machine, --mode or --engine
    override), make the run folder with its plan.yaml, turn SIGTERM and SIGINT into a cancel,
    and run the plan. Returns the exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", help="run plan YAML (see plans/)")
    ap.add_argument("--out", default=None, help="run folder (default results/<machine>-<date-time>)")
    ap.add_argument("--machine", default=None, help="override the plan's machine")
    ap.add_argument("--mode", choices=planmod.MODES, default=None, help="override the plan's mode")
    ap.add_argument("--engine", choices=planmod.ENGINES, default=None, help="override the plan's engine")
    a = ap.parse_args(argv)
    raw = yaml.safe_load(Path(a.plan).read_text(encoding="utf-8"))
    for k in ("machine", "mode", "engine"):
        if getattr(a, k):
            raw[k] = getattr(a, k)
    try:
        p = planmod.normalize(raw)
    except planmod.PlanError as e:
        sys.exit(f"plan error: {e}")
    out = Path(a.out) if a.out else config.RESULTS / f"{p.get('machine') or socket.gethostname().split('.')[0]}-{time.strftime('%Y%m%d-%H%M')}-{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists() or (out / "publication.json").exists():
        ap.error("choose an unused output directory")
    (out / "plan.yaml").write_text(yaml.safe_dump(p, sort_keys=False), encoding="utf-8")
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    print(f"== plan {p['name']} ({p['mode']}, engine {p['engine']}, {p['repeats']} repeat(s)); results in {out}", flush=True)
    from bench.publish.export import begin, finish

    runner = Runner(p, out)
    domains = ["short" if k == "chatbot_sharegpt" else k for k, v in p["cells"].items() if v]
    begin(out, p.get("machine") or config.MACHINE, domains)
    try:
        return runner.execute()
    finally:
        try:
            path = finish(out, "failed" if runner.state == "running" else runner.state)
            if path:
                print(f"Ready for collection: {path}")
        except Exception as exc:
            print(f"Dashboard export pending: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
