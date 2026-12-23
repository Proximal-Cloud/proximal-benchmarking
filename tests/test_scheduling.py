#!/usr/bin/env python3
"""Scheduling and run safety, no GPU needed (~15 s): the GPUs and model servers a plan holds, two jobs
at the same time, cancel while a job is being launched, the nightly run's reservation, the plan runner
stopping only the model servers it started, repeats whose total is zero, and plan validation.

    python tests/test_scheduling.py
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_tmp = Path(tempfile.mkdtemp(prefix="scheduling-"))
# Its own empty data folder, results and index, whatever the shell exported (scripts/env.sh exports these).
os.environ.update(DATA_ROOT=str(_tmp / "data"), BENCH_RESULTS=str(_tmp / "results"), BENCH_MACHINE="cdac")
for key in ("TF_HOME", "HF_HOME", "VENVS", "INPUTS", "BENCH_DB", "BENCH_ALERT_WEBHOOK", "TP"):
    os.environ.pop(key, None)
os.chdir(ROOT)

from app import config, db, jobs, machine, plan_run  # noqa: E402
from app import plan as planmod  # noqa: E402

assert Path(tempfile.gettempdir()).resolve() in config.DB_PATH.resolve().parents, f"refusing to test against {config.DB_PATH}"
_real_popen = subprocess.Popen
GPUS = [{"index": i, "name": "test GPU", "tier": 1, "driver": "test", "memory_gb": 80} for i in range(3)]


def sleeper(*_args, **_kwargs):
    """Stands in for a job's process: it sleeps in its own process group, as a real job runs."""
    return _real_popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def plan(**raw) -> dict:
    """A validated plan for the vLLM engine on this test machine."""
    return planmod.normalize({"name": "t", "mode": "quick", "engine": "vllm", "machine": "cdac", **raw})


class Machine(unittest.TestCase):
    """Three fake GPUs (NVIDIA unless a test says otherwise), an empty run index and a fresh job runner."""

    backend = "cuda"

    def setUp(self):
        self.patches = [mock.patch.object(machine, "detect_gpus", lambda: GPUS),
                        mock.patch.object(machine, "gpu_backend", lambda: self.backend)]
        for p in self.patches:
            p.start()
        db.execute("DELETE FROM runs")
        self.runner = jobs.JobRunner()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        for proc in self.runner.procs.values():
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def status(self, rid: str) -> str:
        """The run's status in the index."""
        return self.runner.get(rid)["status"]


class Scheduling(Machine):
    def test_two_jobs_on_different_gpus_run_together_and_shared_gpus_or_servers_wait(self):
        tutor0 = self.runner.submit(plan(cells={"socratic": ["gemma31b-w4"]}, gpus={"llm": "0"}), "t")["id"]
        asr1 = self.runner.submit(plan(cells={"asr": ["indic-transcribe"]}, gpus={"speech": "1"}), "t")["id"]
        tutor2 = self.runner.submit(plan(cells={"socratic": ["gemma31b-w4"]}, gpus={"llm": "2"}), "t")["id"]
        asr0 = self.runner.submit(plan(cells={"asr": ["indic-transcribe"]}, gpus={"speech": "0"}), "t")["id"]
        self.assertEqual(self.runner.get(tutor0)["resources"], ["port:8001", "service:gemma31b-w4"])
        with mock.patch.object(jobs.subprocess, "Popen", side_effect=sleeper):
            self.runner._tick()
        self.assertEqual([self.status(r) for r in (tutor0, asr1, tutor2, asr0)], ["running", "running", "queued", "queued"])
        self.assertEqual(self.runner.busy(), {0: tutor0, 1: asr1})
        # GPU 2 is free, but serve_llm.sh has one gemma31b-w4 server (one name, one port) and the first job owns it
        self.assertEqual((self.runner.get(tutor2)["waiting_for"], self.runner.get(tutor2)["waiting_for_servers"]), ([], ["gemma31b-w4"]))
        self.assertEqual(self.runner.get(asr0)["waiting_for"], ["0"])

        self.runner.procs[tutor0].kill()                   # the first job ends: both waiting jobs can start
        self.runner.procs[tutor0].wait()
        with mock.patch.object(jobs.subprocess, "Popen", side_effect=sleeper):
            self.runner._tick()
        self.assertEqual([self.status(r) for r in (tutor0, asr1, tutor2, asr0)], ["failed", "running", "running", "running"])

    def test_a_queued_job_cancelled_before_launch_never_starts(self):
        rid = self.runner.submit(plan(cells={"asr": ["indic-transcribe"]}), "t")["id"]
        self.assertEqual(self.runner.cancel(rid)["status"], "cancelled")
        with mock.patch.object(jobs.subprocess, "Popen", side_effect=sleeper) as popen:
            self.assertFalse(self.runner._launch(rid))
            self.runner._tick()
        popen.assert_not_called()
        self.assertEqual(self.status(rid), "cancelled")

    def test_a_cancel_during_launch_waits_for_it_and_then_stops_the_job(self):
        rid = self.runner.submit(plan(cells={"asr": ["indic-transcribe"]}), "t")["id"]
        seen = {}
        cancelled = threading.Event()

        def launch_while_cancel_is_pressed(*args, **kwargs):
            """Cancel arrives after the launch read the run as queued, before the process exists."""
            def press_cancel():
                seen["run"] = self.runner.cancel(rid)
                cancelled.set()
            threading.Thread(target=press_cancel).start()
            seen["cancel_got_in_first"] = cancelled.wait(0.5)
            return sleeper()

        with mock.patch.object(jobs.subprocess, "Popen", side_effect=launch_while_cancel_is_pressed):
            self.assertTrue(self.runner._launch(rid))
        self.assertFalse(seen["cancel_got_in_first"])      # it waited for the launch to be recorded...
        self.assertTrue(cancelled.wait(10))
        self.assertTrue(seen["run"]["cancelling"])         # ...then found the job running, with its pid, and stopped it
        self.assertEqual(self.runner.procs[rid].wait(10), -signal.SIGTERM)
        self.runner._tick()
        self.assertEqual(self.status(rid), "cancelled")

    def test_cancel_signals_a_running_job_once(self):
        rid = self.runner.submit(plan(cells={"asr": ["indic-transcribe"]}), "t")["id"]
        with mock.patch.object(jobs.subprocess, "Popen", side_effect=sleeper):
            self.runner._tick()
        with mock.patch.object(jobs.JobRunner, "_signal") as signal_:
            self.runner.cancel(rid)
            self.runner.cancel(rid)          # pressed again while the first cancel is still stopping the job
        self.assertEqual(signal_.call_count, 1)

    def test_the_nightly_reservation_and_web_jobs_keep_out_of_each_other(self):
        nightly = plan(cells={"socratic": ["gemma31b-w4"]}, gpus={"llm": "0"})
        d = config.RESULTS / "cdac-nightly"
        d.mkdir(parents=True, exist_ok=True)
        need, servers = jobs.gpus_for(nightly), planmod.servers_needed(nightly)
        proc = self.runner.start_reserved(d.name, nightly, d, need, servers, sleeper, "nightly", "nightly")
        self.runner.procs["for-cleanup"] = proc
        row = self.runner.get(d.name)
        self.assertEqual((row["status"], row["source"], row["pid"], row["gpus"]), ("running", "nightly", proc.pid, [0]))
        self.assertIn(d.name, jobs.active_runs())

        web = self.runner.submit(plan(cells={"asr": ["indic-transcribe"]}, gpus={"speech": "0"}), "t")["id"]
        with mock.patch.object(jobs.subprocess, "Popen", side_effect=sleeper):
            self.runner._tick()
        self.assertEqual(self.runner.get(web)["waiting_for"], ["0"])       # the web job waits for the nightly run's GPU

        launch = mock.Mock(side_effect=sleeper)
        with self.assertRaises(jobs.Busy) as busy:                         # a second nightly run doesn't start on top
            self.runner.start_reserved("second", nightly, d, need, servers, launch, "nightly", "nightly")
        self.assertCountEqual(busy.exception.runs, [d.name, web])
        with self.assertRaises(jobs.Busy):                                 # nor does anything that needs its GPU or server
            self.runner.start_reserved("third", nightly, d, [2], servers, launch, "nightly", "nightly", when_idle=False)
        launch.assert_not_called()
        self.assertIsNone(self.runner.get("second"))

        proc.kill()
        proc.wait()
        self.runner.close(d.name, -9, wait_s=0)
        self.assertEqual(self.status(d.name), "failed")
        self.assertEqual(self.runner.busy(), {})


class IntelScheduling(Machine):
    backend = "xpu"

    def test_a_model_that_needs_two_intel_cards_holds_both(self):
        tutor = plan(cells={"socratic": ["gemma31b-w4"], "asr": ["indic-transcribe"]}, gpus={"llm": "0", "speech": "2"})
        self.assertEqual(jobs.gpus_for(tutor), [0, 1, 2])
        self.assertEqual(planmod.llm_gpu_ids(tutor, 3, "xpu"), {"gemma31b-w4": "0,1"})
        self.assertEqual(planmod.llm_gpu_ids(tutor, 1, "xpu"), {"gemma31b-w4": "0"})      # no second card to add
        self.assertEqual(planmod.llm_gpu_ids(tutor, 3, "cuda"), {"gemma31b-w4": "0"})
        with mock.patch.dict(os.environ, {"TP": "1"}):
            self.assertEqual(planmod.llm_gpu_ids(tutor, 3, "xpu"), {"gemma31b-w4": "0"})
        self.assertEqual(planmod.model_gpus("gemma26b-a4b-fp8", "0", 3, "xpu"), "0")         # only the 31B model needs two cards
        self.assertEqual(planmod.model_gpus("gemma31b-w4", "0,2", 3, "xpu"), "0,2")          # a list is used as given

        rid = self.runner.submit(plan(cells={"socratic": ["gemma31b-w4"]}, gpus={"llm": "0"}), "t")["id"]
        on_second_card = self.runner.submit(plan(cells={"asr": ["indic-transcribe"]}, gpus={"speech": "1"}), "t")["id"]
        with mock.patch.object(jobs.subprocess, "Popen", side_effect=sleeper):
            self.runner._tick()
        self.assertEqual(self.runner.get(rid)["gpus"], [0, 1])
        self.assertEqual(self.runner.get(on_second_card)["waiting_for"], ["1"])


class OwnServers(unittest.TestCase):
    """The plan runner, with every command recorded instead of run."""

    def setUp(self):
        self.signals = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        self.commands, self.stops = [], []

    def tearDown(self):
        for sig, handler in self.signals.items():      # the runner ignores signals while it cleans up
            signal.signal(sig, handler)

    def runner(self, backend="cuda", cancel_at=None, **raw) -> plan_run.Runner:
        """A Runner for the plan whose commands are recorded: model servers start and stop at once,
        benchmarks succeed without output, and the command containing `cancel_at` is cancelled."""
        with mock.patch.object(machine, "detect_gpus", lambda: GPUS), mock.patch.object(machine, "gpu_backend", lambda: backend):
            r = plan_run.Runner(plan(**raw), Path(tempfile.mkdtemp(dir=_tmp)))

        def record(cmd, log=None, env=None):
            cmd = [str(c) for c in cmd]
            self.commands.append((cmd, env or {}))
            if cancel_at and cancel_at in " ".join(cmd):
                raise plan_run.Cancelled()
            return 0
        r.run = record
        r.must = record
        return r

    def execute(self, r: plan_run.Runner) -> str:
        """Run the plan; returns the final state. Records each server stop."""
        def stop(cmd, **kwargs):
            self.stops.append(cmd[2] if cmd[:2] == ["scripts/serve_llm.sh", "stop"] else cmd)
            return subprocess.CompletedProcess(cmd, 0)
        with mock.patch.object(plan_run.subprocess, "run", side_effect=stop), \
                mock.patch.object(plan_run.registry, "have_weights", lambda repo: True):
            r.execute()
        return r.state

    def command(self, script: str) -> tuple[list, dict]:
        """The recorded command that runs this script, and its environment."""
        return next((cmd, env) for cmd, env in self.commands if script in " ".join(cmd))

    def test_a_finished_run_stops_only_the_servers_it_started(self):
        r = self.runner(cells={"socratic": ["gemma31b-w4"], "asr": ["indic-transcribe"], "tts": ["indic-speak"]},
                        gpus={"llm": "0", "speech": "1"})
        self.execute(r)
        self.assertEqual(self.stops, ["gemma31b-w4", "indic-speak"])        # never `stop all`: another job may be running
        self.assertEqual(r.owned, [])
        cmd, env = self.command("serve_llm.sh gemma31b-w4")
        self.assertEqual(env["GPU_IDS"], "0")
        cmd, _ = self.command("bench.workloads.llm.sessions")
        self.assertEqual(cmd[cmd.index("--gpus"):cmd.index("--gpus") + 4], ["--gpus", "0", "--gpu-count", "1"])
        _, env = self.command("bench.workloads.asr.offline")
        self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["ZE_AFFINITY_MASK"]), ("1", None))

    def test_exporter_preflight_fails_before_server_start(self):
        runner = self.runner(cells={"socratic": ["gemma31b-w4"]})
        runner.must = mock.Mock(side_effect=RuntimeError("missing SDK"))
        self.assertEqual(self.execute(runner), "failed")
        runner.must.assert_called_once_with([runner.py, "-m", "bench.evidence.preflight"])
        self.assertFalse(self.commands)

    def test_asr_fallback_only_before_native_result(self):
        runner = self.runner(cells={"asr": ["indic-transcribe"]}, gpus={"speech": "1"})
        runner.run = mock.Mock(return_value=1)
        runner.must = mock.Mock()
        runner.asr(runner.out)
        self.assertIn("hf", runner.must.call_args.args[0])
        runner.must.reset_mock()
        (runner.out / "asr.json").write_text('{"backend":"nemo"}')
        with self.assertRaisesRegex(RuntimeError, "Preserved"):
            runner.asr(runner.out)
        runner.must.assert_not_called()

    def test_an_asr_run_stops_no_server_at_all(self):
        self.execute(self.runner(cells={"asr": ["indic-transcribe"]}, gpus={"speech": "1"}))
        self.assertEqual(self.stops, [])

    def test_a_cancelled_run_stops_only_the_servers_it_started(self):
        r = self.runner(cancel_at="bench.workloads.llm.sessions", cells={"socratic": ["gemma31b-w4"], "tts": ["indic-speak"]})
        self.assertEqual(self.execute(r), "cancelled")
        self.assertEqual(self.stops, ["gemma31b-w4"])                     # Indic-Speak was never started here
        r = self.runner(cancel_at="--mode vllm", cells={"socratic": ["gemma31b-w4"], "tts": ["indic-speak"]})
        self.stops.clear()
        self.assertEqual(self.execute(r), "cancelled")
        self.assertEqual(self.stops, ["gemma31b-w4", "indic-speak"])

    def test_one_step_list_drives_progress_and_execution(self):
        r = self.runner(cells={"socratic": ["gemma31b-w4"], "chatbot_sharegpt": ["gemma31b-w4"], "asr": ["indic-transcribe"]})
        r.plan_steps("")
        shown = [s["key"] for s in r.steps]
        self.assertEqual(shown, ["serve:gemma31b-w4", "socratic:gemma31b-w4", "chatbot_sharegpt:gemma31b-w4", "asr", "report"])
        self.assertEqual([s["key"] for s in r.pass_steps("") if s["key"]], shown)
        r.steps.clear()

        def serve_fails(cmd, log=None, env=None):
            if "serve_llm.sh" in " ".join(map(str, cmd)):
                raise RuntimeError("server didn't start")
            return 0
        r.must = serve_fails
        self.execute(r)
        self.assertEqual({s["key"]: s["state"] for s in r.steps}["socratic:gemma31b-w4"], "skipped")
        self.assertEqual({s["key"]: s["state"] for s in r.steps}["chatbot_sharegpt:gemma31b-w4"], "skipped")
        self.assertEqual(self.stops, ["gemma31b-w4"])     # it may have half-started: stopped all the same

    def test_on_intel_the_model_gets_both_cards_and_speech_gets_the_intel_mask(self):
        sharegpt = config.INPUTS / "datasets" / "ShareGPT_V3_unfiltered_cleaned_split.json"
        sharegpt.parent.mkdir(parents=True, exist_ok=True)
        sharegpt.write_text("[]")
        r = self.runner(backend="xpu", cells={"socratic": ["gemma31b-w4"], "chatbot_sharegpt": ["gemma31b-w4"], "ocr": ["indic-ocr"]},
                        gpus={"llm": "0", "speech": "2"})
        self.execute(r)
        _, env = self.command("serve_llm.sh gemma31b-w4")
        self.assertEqual(env["GPU_IDS"], "0,1")
        for script in ("bench.workloads.llm.sessions", "bench.workloads.llm.standard"):     # both charge for the two cards
            cmd, _ = self.command(script)
            self.assertEqual(cmd[cmd.index("--gpus"):cmd.index("--gpus") + 4], ["--gpus", "0,1", "--gpu-count", "2"], script)
        _, env = self.command("bench.workloads.ocr.run")
        self.assertEqual((env["ZE_AFFINITY_MASK"], env["CUDA_VISIBLE_DEVICES"]), ("2", None))
        self.assertEqual(r.setup["gpu_ids"]["llm"], "0,1")


class Repeats(unittest.TestCase):
    def test_repeats_whose_total_is_zero_are_still_reported(self):
        with mock.patch.object(machine, "detect_gpus", lambda: []):
            r = plan_run.Runner(plan(engine="demo", repeats=3, cells={"chatbot_sharegpt": ["gemma31b-w4"]}),
                                Path(tempfile.mkdtemp(dir=_tmp)))
        for i, total in ((1, 0.0), (2, 0.0), (3, None)):         # rep3's report could not be read
            (r.out / f"rep{i}").mkdir()
            if total is not None:
                (r.out / f"rep{i}" / "report.json").write_text(json.dumps({"total_usd_month_at_util": total, "rep": i}))
        r.pick_middle(["rep1/", "rep2/", "rep3/"])
        self.assertEqual(json.loads((r.out / "repeats.json").read_text())["reported"], "rep1")
        self.assertEqual(json.loads((r.out / "report.json").read_text())["total_usd_month_at_util"], 0.0)


class PlanChecks(unittest.TestCase):
    def test_load_levels_as_typed(self):
        for typed, levels in (("2,", [2]), ("2, 8", [2, 8]), ("2 8", [2, 8]), (" 16 ", [16]), ([2, "8"], [2, 8]), (4, [4])):
            self.assertEqual(plan(cells={"socratic": ["gemma31b-w4"]}, levels={"socratic": typed})["levels"], {"socratic": levels}, typed)
        self.assertEqual(plan(cells={"socratic": ["gemma31b-w4"]}, levels={"socratic": ""})["levels"], {})
        for typed in ("2,x", "2.5", "-2", "0", "5000", [True], {"a": 1}):
            with self.assertRaises(planmod.PlanError, msg=repr(typed)):
                plan(cells={"socratic": ["gemma31b-w4"]}, levels={"socratic": typed})

    def test_price_overrides(self):
        self.assertEqual(plan(cells={"asr": ["indic-transcribe"]}, usd_per_gpu_hour="2.5")["usd_per_gpu_hour"], 2.5)
        for price in ("abc", "0", -1, 1000, "inf", "nan", "1e400", [1]):
            with self.assertRaises(planmod.PlanError, msg=repr(price)):
                plan(cells={"asr": ["indic-transcribe"]}, usd_per_gpu_hour=price)

    def test_servers_a_plan_holds(self):
        self.assertEqual(planmod.servers_needed(plan(cells={"tts": ["indic-speak"]})), ["port:8004", "service:indic-speak"])
        self.assertEqual(planmod.servers_needed(plan(engine="demo", cells={"socratic": ["gemma31b-w4"]})), [])


class Transactions(unittest.TestCase):
    def test_a_failed_transaction_changes_nothing_and_an_inner_one_joins_the_outer(self):
        db.execute("DELETE FROM runs WHERE id LIKE 'tx-%'")
        with self.assertRaises(RuntimeError):
            with db.transaction():
                db.execute("INSERT INTO runs (id, status, dir, created) VALUES ('tx-1', 'done', '.', '2026-01-01')")
                with db.transaction():
                    db.execute("INSERT INTO runs (id, status, dir, created) VALUES ('tx-2', 'done', '.', '2026-01-01')")
                raise RuntimeError("stop")
        self.assertEqual(db.query("SELECT id FROM runs WHERE id LIKE 'tx-%'"), [])
        with db.transaction():
            db.execute("INSERT INTO runs (id, status, dir, created) VALUES ('tx-3', 'done', '.', '2026-01-01')")
        self.assertEqual(db.query("SELECT id FROM runs WHERE id LIKE 'tx-%'"), [{"id": "tx-3"}])


if __name__ == "__main__":
    unittest.main()
