# Compare LLM Scaler with upstream vLLM on Intel

Use the same two Arc Pro B70s for both servers.
LLM Scaler uses Docker and defaults to `intel/llm-scaler-vllm:1.5`.
Upstream vLLM uses the existing runtime.
Both runs use the cached Gemma 4 31B QAT checkpoint, 40,960 context tokens, and prefix caching.
Intel documents online FP8 and symmetric INT4 for Gemma 4 31B.
Confirm that the exact QAT checkpoint works in the smoke test before running the comparison.
[Intel LLM Scaler release notes](https://github.com/intel/llm-scaler/releases/tag/vllm-1.5)

Pull this benchmarking branch on the Intel host and run these commands from its checkout.
Use the same upstream XPU environment as the earlier benchmark.
If the environment or model cache needs setup, run `scripts/00_prep_machine.sh` and `scripts/01_download_models.sh` first.

```bash
source scripts/env.sh
export MACHINE=intel MODELS=gemma31b-w4 LLM_GPU=0,1
export SKIP_BODHAN=1 SKIP_TTS_VLLM=1 MAXLEN=40960 KV_FP8=0
export VLLM_BENCH_CMD="$VENVS/vllm/bin/vllm"
ls "$HF_HOME/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots"
export GEMMA_REVISION='cached-snapshot-commit'
docker pull intel/llm-scaler-vllm:1.5
export LLM_SCALER_IMAGE="$(docker image inspect --format '{{index .RepoDigests 0}}' intel/llm-scaler-vllm:1.5)"
```

Replace `cached-snapshot-commit` with the snapshot used for both runs.
Confirm both GPUs are idle and port 8001 is free before starting.
The first LLM Scaler start can spend more than 15 minutes compiling and warming up XPU kernels.
The launcher waits up to 45 minutes for LLM Scaler and 15 minutes for upstream vLLM.
Set `LLM_STARTUP_TIMEOUT` in seconds to override either limit.
If XPU compilation exhausts host RAM and the system starts swapping, retry with `LLM_ENFORCE_EAGER=1`.
If eager startup runs out of GPU memory while allocating KV cache, set `LLM_GPU_MEMORY_UTIL=0.80` to leave more GPU memory free.
Use the same eager and GPU memory settings for both engines when measuring a matched comparison.

```bash
for engine in vllm llm-scaler; do
  if LLM_ENGINE="$engine" GPU_IDS="$LLM_GPU" scripts/serve_llm.sh gemma31b-w4 &&
     scripts/smoke_llm.sh gemma31b-w4 8001; then
    LLM_ENGINE="$engine" scripts/serve_llm.sh stop gemma31b-w4
  else
    echo "Smoke test failed for $engine"
    break
  fi
done
```

If LLM Scaler cannot serve the exact checkpoint at full context, keep its startup logs.
Use the same alternative checkpoint and precision on both stacks for a matched rerun.
Comparisons with different quantization settings describe the deployed stacks.

After both smoke tests pass, run the paired benchmark with four concurrent Socratic students and sixteen concurrent ShareGPT requests.
Use the standard measurement duration and prompt count.
For repeated pairs, alternate engine order.

```bash
export QUICK=0 SOCRATIC_CONCURRENCY=4 PUBLIC_CONCURRENCY=16
LLM_ENGINE=vllm scripts/run_all.sh &&
LLM_ENGINE=llm-scaler scripts/run_all.sh
```

Pass the printed result directories to the comparison script in run order.

```bash
"$VENVS/bench/bin/python" -m bench.reporting.compare_llm "results/VLLM-RUN" "results/LLM-SCALER-RUN"
```

The comparison shows throughput, p95 latency, errors, and available cache metrics at each level.
It marks missing levels and shows the Socratic operating point and GPU-seconds per student-day for each repeat.
The `serve_*.log` files record launch arguments and the engine package or image ID.
Keep these logs and the raw results with the report.

## Profile a separate run with Intel APS

Run the timed comparison first.
Then collect APS profiles in a separate pass with the same engine settings and concurrency.
APS launched this way profiles the host-side runner and its child processes.
Docker starts the LLM Scaler workers outside that process tree.
Use the benchmark's XPU telemetry for GPU measurements or attach VTune to the workers for server-side profiling.

```bash
source /opt/intel/oneapi/vtune/latest/apsvars.sh
mkdir -p results/profiles
engine=llm-scaler
aps -r="results/profiles/aps-${engine}-$(date +%Y%m%d-%H%M%S)" \
  env QUICK=0 LLM_ENGINE="$engine" SOCRATIC_CONCURRENCY=4 PUBLIC_CONCURRENCY=16 \
  bash scripts/run_all.sh
```

Repeat with `engine=vllm` to profile the upstream run.
Keep the APS report with its corresponding benchmark logs.
[Intel APS guide](https://www.intel.com/content/www/us/en/docs/vtune-profiler/get-started-application-snapshot/2024-1/overview.html)

The [Gemma B70 throughput measurements and replay commands](gemma.md) cover the patched two-card and four-card configurations.

## Collect evidence for Intel

If a run hits a Xe engine reset, a timed-out job, or a device loss, collect one package for the vendor:

```bash
scripts/collect_intel_evidence.sh \
  --since "2026-11-23 12:40" --until "2026-11-23 15:30" \
  --runs results/intel-benchmark
```

It writes `results/intel-evidence-<host>-<UTC>.tar.gz` and a `.sha256` file.
The package holds the kernel log, every Xe devcoredump under `results/`, the `xpu-smi` state, stack and firmware versions, the host layout, and the run logs.
Fill in `00-summary.txt` inside the package before you send it.
Copy a live devcoredump as soon as the kernel prints its path: the kernel deletes it after the devcoredump timeout.
