# Proximal benchmarking

Measures what one **student-day** of an AI tutor costs to serve on a given machine,
using open-weight models on your own GPUs. One command runs every benchmark and
writes a self-contained HTML report you can open in any browser and share.

| Start here | Use this when you need to |
| --- | --- |
| [Hardware decision table](docs/benchmark-reports/hardware-comparison.md#page-12) · [Reports](docs/benchmark-reports/README.md) | Choose a configuration and check its limits |
| [CPU demo](plans/demo.yaml) · [Quick GPU plan](plans/quick.yaml) · [Web app](docs/guides/web.md) | Run an experiment |
| [Scoring and saved results](docs/methods.md) | Change a target or price without another inference run |
| [Models and data](DATASETS-AND-MODELS.md) · [Documentation index](docs/README.md) | Find inputs, guides and open decisions |

For the four-card Intel host, see the [B70 latency and throughput profiles](docs/intel-b70.md).

A student-day, as specified in `config/spec.yaml`:

| Line | Daily volume | Model benchmarked |
| --- | --- | --- |
| 1. ASR (speech to text) | 10 min of audio | Bodhan Indic-Transcribe-core |
| 2. TTS (text to speech) | 10 min of audio | Bodhan Indic-Speak |
| 3. OCR | 10 pages | Bodhan IndicOCR |
| 4. Tutor LLM | 2M cached + 100K new input + 100K output tokens | Gemma 4 31B (4-bit) |

The report converts measured throughput into **GPU-seconds per unit**, prices them at
your machine's $/GPU-hour, and compares the result with hosted-API list prices and a
$2/student-month target. Every $ figure in the report can be repriced in the browser.

---

## What you need

- **Linux with NVIDIA GPUs** and a recent driver (tested: 3× A100 40GB PCIe, driver 595, CUDA 13.2, Ubuntu 24.04).
  Intel XPU works too (for example B70 32GB).
  That machine has `xpu-smi`, not `nvidia-smi`.
  The prep script installs the XPU vLLM wheel and does not install NVIDIA packages.
  - Gemma 4 31B (4-bit) needs one GPU with **40 GB or more**.
    A 32 GB B70 has about 3 GiB left for KV cache, and a 40K context needs about 7 GiB.
    On that machine the serve script uses two B70s (tensor parallel).
  - ASR, TTS and OCR need about 10 GB each and run on another GPU, or on the same GPU afterwards on a 1-GPU machine.
- **About 150 GB of free disk** for Python environments, model weights and test inputs.
- **Internet access** from the machine (Hugging Face, PyPI). No sudo and no Docker needed.
- **A Hugging Face account** that has accepted the terms of the models you'll download.
  At minimum, open the pages of `google/gemma-4-31B-it-qat-w4a16-ct` and of each `bodhan-ai/...` model
  (Indic-Transcribe-core, Indic-Speak, IndicOCR; Indic Open Model License) and accept their terms.
- **tmux**, so a 3-hour run survives a dropped SSH connection.

---

## Step by step

All commands run on the benchmark machine unless a step says otherwise.

### 1. Get the code

```bash
git clone https://github.com/Proximal-Cloud/proximal-benchmarking.git
cd proximal-benchmarking
```

### 2. Choose where the big files go

Everything large goes under `DATA_ROOT` (default `/data`). If you can't write to `/data`,
pick a folder with ~150 GB free and export it **before** sourcing the environment.
Do this in every new shell:

```bash
export DATA_ROOT=/data            # or e.g. $HOME/bench-data
source scripts/env.sh
```

### 3. Add your machine's price

Open `config/spec.yaml` and add your machine under `machines:` with its cost per
GPU-hour (what you pay, or your internal cost):

```yaml
machines:
  cdac:
    label: C-DAC Airawat (cn14, A100 40GB PCIe)
    usd_per_gpu_hour: 0.20
    hosts: ["cn14*"]
  mybox:                          # the name you'll pass as MACHINE=mybox
    label: My lab box (2x L40S)
    usd_per_gpu_hour: 0.65
    hosts: []                     # optional: hostname patterns that mean this machine
```

You can still change the price later without re-running anything (see "Reprice a report").

### 4. Install the Python environments (~15 min)

```bash
scripts/00_prep_machine.sh
```

This checks the GPUs and disk, installs `uv`, then builds two environments:
`$VENVS/vllm` (vLLM 0.23 on NVIDIA, vLLM 0.34 XPU on Intel, ~10 GB) and `$VENVS/bench` (the benchmark clients).
On Intel, do not install the PyPI `vllm` package.
That wheel is CUDA-only and pulls `nvidia-*` packages.

### 5. Log in to Hugging Face (once per machine)

Use the team's **Proximal** Hugging Face account (the one that accepted the Gemma and Bodhan
terms), not a personal account. Create a **read** token for it at
<https://huggingface.co/settings/tokens>, then:

```bash
$VENVS/bench/bin/python -c "from huggingface_hub import login; login()"
```

Paste the token when asked. It's stored under `$HF_HOME` on the machine, not in this repo.
Never paste the token into chat, a ticket or a commit.
Don't use `pip install` on the system Python: Ubuntu blocks it ("externally managed"),
and everything needed is already in the environments from step 4.

### 6. Download the models and the public benchmark data (~35 GB)

```bash
scripts/01_download_models.sh
```

This downloads Gemma 4 31B, the three Bodhan models and ShareGPT (the public chat
dataset used for the public LLM benchmark). Anything already on the machine is skipped,
so it's safe to re-run if the connection drops.

### 7. Set up the ASR / TTS / OCR models

```bash
scripts/02_setup_bodhan_envs.sh
```

This adds three small packages to the vLLM environment, and the Bodhan models run from there.
If a Bodhan model later fails because of a package clash with vLLM, re-run with
`SEPARATE_ENVS=1` to give each model its own environment.

### 8. Build the test inputs (ASR recordings, OCR pages)

```bash
$VENVS/tts/bin/python -m bench.datasets.public --out "$INPUTS" --cache "$TF_HOME/dataset-cache"
```

This downloads and trims public datasets: children's and adult read speech in Hindi, Marathi
and Kannada for ASR, and handwritten answers, textbook pages and scanned book pages for OCR.
The summary at the end says how many clips and pages it made. If a source fails, run it
again with `--inspect` to see that dataset's columns, or `--only <name>` to retry just that source.

> **Licences:** some of these datasets are non-commercial or research-only. Use them for
> internal benchmarking only; don't redistribute them or train on them. `$INPUTS/SOURCES.md` lists each one.

If you skip this step, the run still works: ASR uses audio generated by the TTS
benchmark and OCR uses placeholder pages. Both make the numbers less realistic.

### 9. Check each model starts (~10 min)

```bash
scripts/serve_llm.sh gemma31b-w4                   # starts Gemma on GPU 0, waits until ready
scripts/smoke_llm.sh gemma31b-w4 8001              # asks one tutoring question; check the reply
scripts/serve_llm.sh stop gemma31b-w4
scripts/smoke_bodhan.sh                            # one TTS sentence, transcribes it back, OCRs one page
```

If Gemma doesn't start, the reason is in `$TF_HOME/logs/tf-gemma31b-w4.log`
(see Troubleshooting).

### 10. Quick dry run (~30 min)

Short load levels, to catch problems before the full run:

```bash
QUICK=1 MACHINE=mybox scripts/run_all.sh
```

It should end with a line starting `Report:`. Open that file to check every section has numbers.

### 11. Full run (~2.5–3 hours)

```bash
tmux new -s bench
cd proximal-benchmarking && export DATA_ROOT=/data && source scripts/env.sh
scripts/serve_llm.sh stop all
mkdir -p results && MACHINE=mybox scripts/run_all.sh 2>&1 | tee results/run_all_$(date +%Y%m%d-%H%M).log
```

Press **Ctrl-b, then d** to leave it running; you can log out. To check on it later:
`tmux attach -t bench`.

The run goes in this order, and each benchmark's log goes in the run's folder as it finishes:

| Order | Benchmark | Load levels | Time |
| --- | --- | --- | --- |
| 1 | Gemma 4 31B, Socratic tutoring sessions (our spec) | 2, 4, 8, 16 students | ~45 min |
| 2 | Gemma 4 31B, public benchmark (ShareGPT via `vllm bench serve`) | 2, 4, 8, 16 requests at once | ~20 min |
| 3 | TTS, one stream end to end | 1 stream | ~10 min |
| 4 | ASR | batch 1 | ~5 min |
| 5 | OCR | 1, 2, 4, 8 model copies | ~40 min |
| 6 | TTS, batched on vLLM | 1–64 streams | ~20 min |
| 7 | Cost report | | seconds |

A failed benchmark leaves the other workloads available for reporting.
Check its recorded outcomes and the runner log.
The sweep writes trial starts, finishes, and exit codes to `trials.tsv`, including ASR fallback attempts.

### 12. Get the report

When the run prints `Report: …/results/report_<machine>-<date-time>.html`, copy it to
your laptop. Run this on the laptop:

```bash
scp '<user>@<server>:<path to proximal-benchmarking>/results/report_<machine>-*.html' .
```

Open it in a browser. All raw results and logs are in `results/<machine>-<date-time>/`.

---

## Comparing benchmark runs

Use the [comparison guide](docs/guides/comparisons.md) for matched trials, context capacity and retrieval.

<a id="full-context-capacity-and-retrieval"></a>
<a id="matched-repetitions"></a>

- [Measure full-context capacity and retrieval](docs/guides/comparisons.md#full-context-capacity-and-retrieval)
- [Compare matched repetitions](docs/guides/comparisons.md#matched-repetitions)

## Web app

Use the [web app guide](docs/guides/web.md) to start the app, set up accounts, run a plan and configure alerts.

<a id="tutor-quality-the-judge-model"></a>
<a id="nightly-run-with-alerts"></a>

- [Set up the tutor judge](docs/guides/web.md#tutor-quality-the-judge-model)
- [Schedule a nightly run with alerts](docs/guides/web.md#nightly-run-with-alerts)

## Reading the report

- **Top bar:** which machine and $/GPU-hour the numbers use. Pick another machine or type
  any price, and every $ figure, ratio and the chart update. **Reset** goes back.
- **Headline cards:** cost per student-day and per student-month at 100% GPU utilization
  ("pure compute") and at the planning utilization (30%), against the $2 target.
- **LLM: Socratic sessions vs public benchmark:** the same model on our long-context tutoring
  workload and on short ShareGPT requests, as $ per 1M output tokens and as a multiple of
  the hosted API price for the same tokens.
- **Unit costs (raw):** GPU-seconds per unit for every line. Multiply by your own $/GPU-second
  to price them yourself.
- **Cost by utilization:** the same costs at 10–100% utilization (share of the day the GPU does useful work).
- **Operating points:** the load each cost is based on (the highest load that met the latency
  targets), with each target and the measured value.
- **Details:** every load level of every benchmark.

## Reprice or rebuild a report without re-running

```bash
source scripts/env.sh
$VENVS/vllm/bin/python -m bench.reporting.cost --results results/<machine>-<date-time>                 # after editing config
$VENVS/vllm/bin/python -m bench.reporting.cost --results results/<machine>-<date-time> --machine mybox
$VENVS/vllm/bin/python -m bench.reporting.cost --results results/<machine>-<date-time> --usd-per-gpu-hour 0.35
```

This rewrites `report.html`, `report.md` and `report.json` inside that run's folder.
Use it after changing the student-day volumes, latency targets, utilization or prices in
`config/spec.yaml`.

## Run options

Set these in front of `scripts/run_all.sh`:

| Variable | Effect |
| --- | --- |
| `MACHINE=<name>` | machine from `spec.yaml` (sets the price; saved with the results) |
| `QUICK=1` | short load levels (~30 min) |
| `MODELS="a b"` | LLMs to run (default: all in `config/llm_targets.yaml`) |
| `SKIP_LLM=1`, `SKIP_SOCRATIC=1`, `SKIP_PUBLIC=1` | skip all LLM benchmarks, or one of the two |
| `KEEP_LLM=1` | do not stop or restart an LLM that is already serving |
| `PREFIX_CACHE=0` (for `scripts/serve_llm.sh`) | serve with prefix caching off, for the cache-off baseline |
| `MAX_MODEL_LEN=N` (for `scripts/serve_llm.sh`) | tutor LLM context length (default 40960); raise it for sessions without compaction |
| `SKIP_BODHAN=1`, `SKIP_TTS_VLLM=1` | skip ASR/one-stream TTS/OCR, or the batched TTS |
| `LLM_GPU=0`, `BODHAN_GPU=2` | which GPUs to use (defaults: first GPU for the LLM, last for the rest) |

## Add another LLM

1. Add it under `models:` in `config/llm_targets.yaml` (name, port, Hugging Face repo, hosted price key).
2. Add a matching case in `scripts/serve_llm.sh` (GPU, port, model, memory share).
3. Add its hosted price under `api_reference.llm` in `config/spec.yaml`.
4. Run `scripts/01_download_models.sh`, then `MODELS="<name>" scripts/run_all.sh`.

It becomes its own numbered line in the report (5. …). The total uses the cheapest LLM.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `error: externally-managed-environment` from pip | Don't install into the system Python. Use the environments: `$VENVS/vllm/bin/python`, `$VENVS/bench/bin/python`. |
| Hugging Face 401 / "gated repo" | Accept the model's terms on its Hugging Face page, then log in (step 5). |
| **On NVIDIA machines only**: Gemma fails to load with a `head_dim` error | transformers is too new. `VIRTUAL_ENV=$VENVS/vllm uv pip install transformers==5.12.1`. **Do not do this on Intel**. |
| `xpu-smi` rejects `--query-gpu`, or the vLLM install pulls `nvidia-*` | Re-run `scripts/00_prep_machine.sh`. Intel uses `xpu-smi discovery` and the XPU wheel. |
| vLLM fails with "Could not find nvcc" | NVIDIA only. Already handled by `VLLM_USE_FLASHINFER_SAMPLER=0` in `scripts/env.sh`; make sure you sourced it. |
| A script exits silently | Source `scripts/env.sh` first, and check `DATA_ROOT` points to a folder you can write to. |
| Downloads keep stalling | Re-run the same script: downloads resume and finished files are skipped. |
| `Cannot find any model weights` | The cache has the tokenizer but not the weights. Re-run `scripts/01_download_models.sh`. Gemma 4 31B (4-bit) needs `model.safetensors`, about 23 GB. Do not delete the cache first: a partial file is resumed. |
| `cannot find -lze_loader` | Triton needs the Level Zero loader to compile XPU kernels. `scripts/env.sh` adds a link when only `libze_loader.so.1` is installed. If the message says the library is missing, install it: `sudo apt-get install -y libze1 libze-dev`. |
| `No such file or directory: 'ocloc'` | Triton needs the Intel offline compiler. Install the package that matches the compute runtime already on the machine: `sudo apt-get install -y intel-ocloc`. |
| KV cache needed is larger than available memory | A 32 GB B70 cannot hold Gemma 4 31B (4-bit) and a 40K context on one GPU. Pull the latest scripts and re-run; they use GPUs 0 and 1. `TP=1 MAXLEN=3456` is only a smoke test and cannot run the 12K system prompt. |
| Any benchmark failed | Its log is in `results/<machine>-<date-time>/<benchmark>.log`; vLLM server logs are in `$TF_HOME/logs/`. |

## Repository layout

See the [benchmark package guide](bench/README.md) for module commands.

| Path | What it does |
| --- | --- |
| `config/spec.yaml` | student-day volumes, machine prices, utilization, latency targets, hosted prices |
| `config/llm_targets.yaml` | the LLMs to benchmark, the Socratic session shape, public-benchmark levels |
| `scripts/env.sh` | folder layout and settings; source it in every shell |
| `scripts/00_prep_machine.sh` … `02_setup_bodhan_envs.sh` | one-time setup (steps 4–7) |
| `scripts/serve_llm.sh`, `smoke_llm.sh`, `smoke_bodhan.sh` | start/stop model servers; quick checks |
| `scripts/run_all.sh` | runs every benchmark, then the report |
| `bench/execution/` | Shared quick and full run settings |
| `bench/workloads/` | LLM, ASR, TTS and OCR inputs and service checks |
| `bench/evidence/` | Versioned records and request journals |
| `bench/reporting/` · `bench/reporting/study.py` | Cost selection, offline scoring and study exports |
| `bench/workloads/llm/sessions.py` | Socratic sessions: concurrent students sharing one system prompt, with history |
| `bench/workloads/llm/standard.py` | public benchmark: `vllm bench serve` on ShareGPT |
| `bench/workloads/tts/run.py`, `bench/workloads/asr/offline.py`, `bench/workloads/ocr/run.py` | the Bodhan benchmarks |
| `bench/reporting/cost.py`, `bench/reporting/html.py` | results → `report.html` / `report.md` / `report.json` |
| `bench/datasets/public.py` | builds ASR recordings and OCR pages from public datasets |
| `app/` | the web app: FastAPI service, job runner, run plans (`app/plan_run.py` also works from the command line) |
| `web/` | the web app's React UI (Vite); built into `web/dist` |
| `plans/` | saved run plans |
| `config/models.yaml` | workloads and the non-LLM models, for the run-plan grid |
| `tests/` | no GPU needed: `bash tests/test_end_to_end.sh` (scripts) and `python tests/test_app.py` (web app) |
| `docs/decisions.md` | answers to the team's questions (compaction, baselines, login, access) and what is still open |

Keep raw benchmark results, logs and downloaded data out of Git (see `.gitignore`).

## Measure served ASR concurrency

Run the following commands in Bash on the accelerator host.
Use the ASR environment and the labeled audio manifest from the input preparation step.
The host needs `aiohttp` in that environment.

```bash
source scripts/env.sh
export "${GPU_VISIBLE_ENV}=0"
"$VENVS/asr/bin/python" -m bench.workloads.asr.served --device "$GPU_BACKEND" --gpu 0 \
  --manifest "$INPUTS/audio/manifest.tsv" --out "results/served-asr-$(date +%Y%m%d-%H%M%S)"
```

The client uploads 16 kHz mono PCM16 WAV files to one warm batch-one worker on loopback.
A golden request must match direct inference before timing starts.
Each level uses the same seeded request sequence.
The sweep stops at the first level with an error or p95 over the ASR latency target in `config/spec.yaml`.
Use `config/served_asr.yaml` or CLI flags to change the load.
For example, `--users 1 2 3 4 --requests 200` also tests the point between two and four clients.
To test paired decoding on Indic-Transcribe-core, add `--backend hf --batch-size 2 --batch-wait-ms 5 --users 2 3 4`.
Each request keeps its own language prompt and audio mask.
The worker starts a singleton when its pairing window expires.
Compare `requests_by_batch_size`, p95 latency, and per-language WER and CER against the batch-one run on the same clips.
Use a new output directory for each repeat.
Inspect `summary.json` for per-language WER and CER, queue time, inference service time, and input audio seconds processed per wall second.
Each line in `requests.jsonl` records one attempt and its transcript or error.
A passing level establishes a latency result on this corpus.
Production sizing also requires an agreed quality threshold, repeat runs, and independent arrivals.

For entity accuracy, task success, and the Voice Arena public tests, see [ASR quality scoring](ASR-QUALITY.md).

For full-length ASR clips and printed or handwritten OCR pages, see [Bodhan dataset evaluation](BODHAN-DATASETS.md).

For concurrent TTS waveform and intelligibility measurements, see [TTS benchmarking](TTS-BENCHMARK.md).

## Compare LLM Scaler with upstream vLLM on Intel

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

### Profile a separate run with Intel APS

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

The [Gemma B70 throughput measurements and replay commands](docs/intel-gemma/README.md) cover the patched two-card and four-card configurations.

### Collect evidence for Intel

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
