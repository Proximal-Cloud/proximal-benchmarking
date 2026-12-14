#!/usr/bin/env python3
"""Run a saved run plan: the same steps as scripts/run_all.sh, chosen by a plan
file instead of environment flags. The web app starts this as a background job;
it works the same from the command line:

    source scripts/env.sh
    python -m app.plan_run plans/quick.yaml                  # results in results/<machine>-<date-time>/
    python -m app.plan_run plans/quick.yaml --engine demo    # no GPU: mock server + fixtures, numbers are not real

It keeps bench/*.py as the engine. It writes run.json in the run folder (the
plan, the setup needed to repeat the run, and live step progress), then the
usual report.html / report.md / report.json.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

from . import config, machine, plan as planmod, registry

ROOT = config.ROOT


class Cancelled(Exception):
    pass


def _on_term(signum, frame):
    """Signal handler for SIGTERM and SIGINT: raise Cancelled so the run stops its servers and ends cleanly."""
    raise Cancelled()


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
        environment for the scripts, detect the GPUs, pick the GPU indices and the Python that runs
        the benchmarks (the app's own for the demo engine), and record the setup."""
        self.plan, self.out = plan, out
        self.reg = registry.load_registry()
        self.demo = plan["engine"] == "demo"
        self.env = config.script_env()
        self.env["HF_HUB_OFFLINE"] = "1"            # everything is pre-downloaded; never wait on the network
        if plan.get("machine"):
            self.env["TF_MACHINE"] = plan["machine"]
            os.environ["TF_MACHINE"] = plan["machine"]
        self.gpus = machine.detect_gpus()
        self.ids = planmod.gpu_ids(plan, len(self.gpus))
        py = config.VENVS / "bench" / "bin" / "python"
        self.py = str(py if py.exists() else config.VENVS / "vllm" / "bin" / "python")
        if self.demo:
            self.py = sys.executable
        self.children: list[subprocess.Popen] = []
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
        return {
            "code_version": sh(["git", "rev-parse", "--short", "HEAD"]) or None,
            "code_dirty": bool(sh(["git", "status", "--porcelain", "--untracked-files=no"])),
            "engine": "demo (mock server + fixtures)" if self.demo else "vLLM",
            "engine_version": None if self.demo or not vpy.exists() else
                sh([str(vpy), "-c", "import importlib.metadata as m; print(m.version('vllm'))"], 60) or None,
            "models": models, "serving": p["serving"], "profile": p["profile"], "compaction": p["compaction"], "judge": p.get("judge", False),
            "profile_settings": self.reg["profiles"].get(p["profile"]),
            "gpu_ids": self.ids, "gpus": self.gpus, "driver": self.gpus[0]["driver"] if self.gpus else None,
            "tier": tier, "tier_label": machine.TIERS[tier], "host": socket.gethostname(),
        }

    def save(self):
        """Write run.json in the run folder: the plan, state, start and end times, setup and steps.
        It is written to a temporary file and then renamed, so a reader never sees half a file."""
        doc = {"id": self.out.name, "plan": self.plan, "state": self.state, "started": self.started,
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
        """Run one command, streaming its output to our stdout (the job log) and to `log`."""
        proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env={**self.env, **(env or {})},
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
        """Start a model server; returns a base URL override (demo) or None (the model's own port)."""
        if self.demo:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            self.mock = subprocess.Popen([sys.executable, "tests/mock_openai_server.py", "--port", str(port)], cwd=ROOT,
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

    def stop(self, name: str = "all"):
        """Stop one model server, or all of them: the mock server for the demo engine,
        otherwise through scripts/serve_llm.sh stop."""
        if self.demo:
            m = getattr(self, "mock", None)
            if m and m.poll() is None:
                m.terminate()
            return
        if (ROOT / "scripts" / "serve_llm.sh").exists() and shutil.which("bash"):
            subprocess.run(["scripts/serve_llm.sh", "stop", name], cwd=ROOT, env=self.env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # ---------------------------------------------------------------- one pass over the plan

    def plan_steps(self, tag: str):
        """Add the steps of one pass over the plan to the progress list, in the order one_pass()
        runs them. `tag` prefixes each step key ('' for a single run, 'rep1/' and so on for repeats)."""
        p, w = self.plan, self.reg["workloads"]
        for m in planmod.llm_models(p):
            self.add_step(f"{tag}serve:{m}", f"Load {self.reg['models'][m]['name']}")
            if m in p["cells"].get("socratic", []):
                self.add_step(f"{tag}socratic:{m}", f"{w['socratic']['label']}: {self.reg['models'][m]['name']}")
                if p.get("judge") and not self.demo:      # the demo engine has no real judge model
                    self.add_step(f"{tag}judge:{m}", f"Tutor judge: {self.reg['models'][m]['name']}")
            if m in p["cells"].get("chatbot_sharegpt", []):
                self.add_step(f"{tag}chatbot_sharegpt:{m}", f"{w['chatbot_sharegpt']['label']}: {self.reg['models'][m]['name']}")
        if "tts" in p["cells"]:
            self.add_step(f"{tag}tts_hf", "TTS, one stream end to end")
        if "asr" in p["cells"]:
            self.add_step(f"{tag}asr", "ASR")
        if "ocr" in p["cells"]:
            self.add_step(f"{tag}ocr", "OCR")
        if "tts" in p["cells"]:
            self.add_step(f"{tag}tts_vllm", "TTS, batched on vLLM")
        self.add_step(f"{tag}report", "Cost report")

    def one_pass(self, R: Path, tag: str):
        """Run the plan once, writing results and logs to folder R: each LLM is served and benchmarked
        in turn, then TTS, ASR and OCR run on the speech GPU, then the cost report is built.
        An LLM benchmark whose model server didn't start is marked skipped."""
        p, quick = self.plan, self.plan["mode"] == "quick"
        R.mkdir(parents=True, exist_ok=True)
        csv = lambda xs: ",".join(str(x) for x in xs)  # noqa: E731

        # ---- LLMs
        for m in planmod.llm_models(p):
            base = None
            with self.step(f"{tag}serve:{m}") as s:
                repo = self.reg["models"][m]["repo"]
                if not self.demo and not registry.have_weights(repo):
                    raise RuntimeError(f"{repo} is not downloaded (run the model download on the Machine page)")
                base = self.serve(m, self.ids["llm"])
            served = s["state"] == "done"
            base_args = ["--base-url", base] if base else []
            if m in p["cells"].get("socratic", []):
                with self.step(f"{tag}socratic:{m}") as s:
                    if not served:
                        s["state"] = "skipped"
                    else:
                        lv = self.levels("socratic")
                        if self.demo:   # the shape tests/test_end_to_end.sh uses
                            args = ["--concurrency", csv(lv or [2, 8]), "--duration", "25", "--warmup-turns", "2", "--grace", "60",
                                    "--turn-output-tokens", "80", "--think-time", "0"]
                        elif quick:
                            args = ["--concurrency", csv(lv or planmod.LEVELS["quick"]["socratic"]), "--duration", "120", "--warmup-turns", "1"]
                        else:
                            args = ["--concurrency", csv(lv or planmod.LEVELS["full"]["socratic"]), "--duration", "300",
                                    "--warmup-turns", "2", "--no-stop-on-slo"]
                        if not p["compaction"]:
                            args.append("--no-compaction")
                        self.must([self.py, "bench/llm_sessions.py", "--target", m, "--profile", p["profile"], "--gpus", self.ids["llm"],
                                   *args, *base_args, "--out", R / f"socratic_{m}.json"], R / f"socratic_{m}.log")
                if p.get("judge") and self.demo:
                    print("   demo engine: the tutor judge needs a real judge model, so it is not run", flush=True)
                elif p.get("judge"):
                    with self.step(f"{tag}judge:{m}") as s:      # while the tutor model is still being served
                        if not served:
                            s["state"] = "skipped"
                        else:
                            self.must([self.py, "bench/tutor_judge.py", "--target", m, "--out", R / f"tutor_judge_{m}.json"],
                                      R / f"tutor_judge_{m}.log")
            if m in p["cells"].get("chatbot_sharegpt", []):
                with self.step(f"{tag}chatbot_sharegpt:{m}") as s:
                    sharegpt = config.INPUTS / "datasets" / "ShareGPT_V3_unfiltered_cleaned_split.json"
                    lv = self.levels("chatbot_sharegpt")
                    if not served:
                        s["state"] = "skipped"
                    elif self.demo:
                        tmp = R / "_demo"
                        (tmp / "tok").mkdir(parents=True, exist_ok=True)
                        (tmp / "sharegpt.json").write_text('[{"conversations":[]}]')
                        self.must([self.py, "bench/standard_bench.py", "--target", m, "--dataset", "sharegpt",
                                   "--dataset-path", tmp / "sharegpt.json", "--tokenizer", tmp / "tok",
                                   "--vllm", f"{sys.executable} tests/fake_vllm.py", *(["--concurrency", csv(lv)] if lv else []),
                                   *base_args, "--out", R / f"public_{m}_sharegpt.json"], R / f"public_{m}_sharegpt.log")
                        shutil.rmtree(tmp, ignore_errors=True)
                    elif not sharegpt.exists() or not sharegpt.stat().st_size:
                        raise RuntimeError(f"ShareGPT isn't in {sharegpt.parent} (run the model download on the Machine page)")
                    else:
                        args = ["--concurrency", csv(lv or planmod.LEVELS["quick"]["chatbot_sharegpt"]), "--num-prompts", "40"] if quick \
                            else (["--concurrency", csv(lv)] if lv else [])
                        self.must([self.py, "bench/standard_bench.py", "--target", m, "--dataset", "sharegpt", "--gpus", self.ids["llm"],
                                   *args, "--out", R / f"public_{m}_sharegpt.json"], R / f"public_{m}_sharegpt.log")
            self.stop(m)

        # ---- ASR / TTS / OCR on the speech GPU
        G = self.ids["speech"].split(",")[0]
        cuda = {"CUDA_VISIBLE_DEVICES": G}
        venv = lambda e: str(config.VENVS / e / "bin" / "python")  # noqa: E731
        inputs = config.INPUTS
        if "tts" in p["cells"]:
            with self.step(f"{tag}tts_hf"):
                if self.demo:
                    self.fixture("tts_hf.json", R)
                else:
                    self.must([venv("tts"), "bench/tts_bench.py", "--mode", "hf", "--gpu", G, "--save-wav-dir", inputs / "tts_wavs",
                               "--out", R / "tts_hf.json"], R / "tts_hf.log", cuda)
        if "asr" in p["cells"]:
            with self.step(f"{tag}asr"):
                if self.demo:
                    self.fixture("asr.json", R)
                else:
                    manifest = inputs / "audio" / "manifest.tsv"
                    if not (manifest.exists() and manifest.stat().st_size):
                        manifest = inputs / "tts_wavs" / "manifest.tsv"     # audio the TTS benchmark generated
                    cmd = [venv("asr"), "bench/asr_bench.py", "--manifest", manifest, "--work-dir", inputs / "asr_utts", "--gpu", G,
                           "--out", R / "asr.json"]
                    if self.run(cmd, R / "asr.log", cuda) != 0:
                        print("   NeMo backend failed; retrying with the hf backend", flush=True)
                        self.must(cmd + ["--backend", "hf"], R / "asr.log", cuda)
        if "ocr" in p["cells"]:
            with self.step(f"{tag}ocr"):
                if self.demo:
                    self.fixture("ocr.json", R)
                else:
                    pages = inputs / "pages"
                    if not pages.exists() or not any(pages.iterdir()):
                        print(f"!! no real pages in {pages}; using placeholder pages (numbers will be optimistic)", flush=True)
                        self.must([venv("ocr"), "bench/prep_inputs.py", "--pages-dir", pages, "--n", "12"], R / "ocr.log", cuda)
                    lv = self.levels("ocr")
                    args = ["--workers", csv(lv or planmod.LEVELS["quick"]["ocr"]), "--pages-per-worker", "5"] if quick \
                        else (["--workers", csv(lv)] if lv else [])
                    self.must([venv("ocr"), "bench/ocr_bench.py", "--pages-dir", pages, "--gpu", G, *args, "--out", R / "ocr.json"],
                              R / "ocr.log", cuda)
        if "tts" in p["cells"]:
            with self.step(f"{tag}tts_vllm"):
                lv = self.levels("tts")
                base = self.serve("indic-speak", G)
                try:
                    if self.demo:
                        args = ["--base-url", base, "--concurrency", csv(lv or [1, 4]), "--duration", "10", "--warmup", "2", "--max-tokens", "100"]
                    elif quick:
                        args = ["--concurrency", csv(lv or planmod.LEVELS["quick"]["tts"]), "--duration", "40", "--warmup", "10"]
                    else:
                        args = ["--concurrency", csv(lv or planmod.LEVELS["full"]["tts"]), "--duration", "120", "--warmup", "20"]
                    self.must([self.py, "bench/tts_bench.py", "--mode", "vllm", "--gpu", G, *args, "--out", R / "tts_vllm.json"],
                              R / "tts_vllm.log")
                finally:
                    self.stop("indic-speak")

        # ---- report
        self.stop("all")
        with self.step(f"{tag}report"):
            price = ["--usd-per-gpu-hour", str(p["usd_per_gpu_hour"])] if p.get("usd_per_gpu_hour") is not None else []
            rc = self.run([self.py, "bench/cost_report.py", "--results", R, *price], R / "report.log")
            if rc != 0 or not (R / "report.json").exists():
                raise RuntimeError("the cost report failed; see report.log")

    def fixture(self, name: str, R: Path):
        """Demo engine: a stored result from a real cn14 run stands in for the GPU benchmark."""
        from common import machine_info
        d = json.loads((ROOT / "tests" / "fixtures" / name).read_text(encoding="utf-8"))
        d["machine"] = machine_info()
        d["demo_fixture"] = True
        (R / name).write_text(json.dumps(d, indent=2), encoding="utf-8")
        print(f"   demo engine: copied the stored result tests/fixtures/{name}", flush=True)

    # ---------------------------------------------------------------- whole run

    def execute(self) -> int:
        """Run the whole plan: list the steps, do one pass per repeat (reporting the middle one when
        there are several), always stop the model servers, and save the final state (done, partial,
        failed or cancelled) in run.json. Returns the exit code: 0 for done or partial, else 1."""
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
            print("\n== cancelled; stopping model servers", flush=True)
            self.state = "cancelled"
        finally:
            for c in list(self.children):
                if c.poll() is None:
                    c.terminate()
            self.stop("all")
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
        ok = sorted((r for r in reps if r["total_usd_month_at_util"]), key=lambda r: r["total_usd_month_at_util"])
        if not ok:
            return
        mid = ok[(len(ok) - 1) // 2]
        for f in (self.out / mid["dir"]).iterdir():
            if f.is_file():
                shutil.copy2(f, self.out / f.name)
        (self.out / "repeats.json").write_text(json.dumps({"repeats": reps, "reported": mid["dir"],
                                                           "rule": "middle result by $/student-month at the planning utilization"}, indent=1))
        print(f"\n== {len(ok)} repeats finished; reporting the middle one ({mid['dir']})", flush=True)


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
    out = Path(a.out) if a.out else config.RESULTS / f"{p.get('machine') or socket.gethostname().split('.')[0]}-{time.strftime('%Y%m%d-%H%M')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.yaml").write_text(yaml.safe_dump(p, sort_keys=False), encoding="utf-8")
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    print(f"== plan {p['name']} ({p['mode']}, engine {p['engine']}, {p['repeats']} repeat(s)); results in {out}", flush=True)
    return Runner(p, out).execute()


if __name__ == "__main__":
    sys.exit(main())
