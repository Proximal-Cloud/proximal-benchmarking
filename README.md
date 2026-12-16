# Proximal benchmarking

Measures what one **student-day** of an AI tutor costs to serve on a given machine,
using open-weight models on your own GPUs. One command runs every benchmark and
writes a self-contained HTML report you can open in any browser and share.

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
$VENVS/tts/bin/python bench/prep_public_inputs.py --out "$INPUTS" --cache "$TF_HOME/dataset-cache"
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

Choose the workload, target, load levels, and stop condition before collecting results.
Use a fresh output directory per trial and record the model and tokenizer revisions, engine image, physical devices, and any shared workloads.
Start each engine afresh, replay the same inputs and seed within each pair, and alternate which engine runs first.

The public LLM test saturates each concurrency level by default.
Set `PUBLIC_REQUEST_RATE=5` with `scripts/run_all.sh` or pass `--request-rate 5` to `bench/standard_bench.py` to offer five requests per second with the same concurrency cap.
Repeat at increasing rates to find where latency increases or completions fall behind.
The tutoring test models users who wait for each reply before issuing the next turn.

The **Run evidence** table gives the counts, duration, stop reason, and observed status for each measured cohort.
Qualification applies to the recorded criteria and observation window.
For tutoring, at least 95% of issued turns must meet both latency targets and fewer than 1% may fail.
Drained requests belong to the window in which they started.
The result JSON retains their session, attempt, timestamps, outcome, and token counts.
Older tutoring files remain available in the detailed report and need a new run to qualify for cost totals.

For ASR, read WER and CER alongside the language counts and unique source clips.
For OCR, the service check covers page completion and latency.
Use labeled pages to measure recognition quality and export predictions for standard scoring.
[OCR benchmarking](OCR-BENCHMARK.md)
For TTS, the HF runner measures generated waveforms. The batched runner estimates audio length from tokens.
Use the same held-out quality set when comparing models or quantization settings.

Compare independent pairs at one load level with the following command.
Repeat `--pair` for each pair, keeping the baseline first even when it ran second.

```bash
python3 bench/paired_stats.py --level 'concurrency 2' --metric joint_passes_per_min \
  --pair results/a1/socratic_model.json results/b1/socratic_model.json \
  --pair results/a2/socratic_model.json results/b2/socratic_model.json
```

The comparison prints every pair and the median within-pair difference.
With at least six independent pairs it also gives a distribution-free 95% interval for the median difference.
Six pairs can still give a wide interval.
For a stability claim, fix the exposure in advance and keep stopped runs, elapsed time, and recovery logs alongside completed runs.

### Full-context capacity and retrieval

Run the client against an existing, dedicated vLLM endpoint.
Each user receives an independent ShareGPT history with exactly the requested number of prompt and output tokens.
The client uses the endpoint's tokenizer.
For example, this command tests 16,384 and 32,768 tokens per user, with 512 output tokens included in each limit.

```bash
python3 bench/standard_bench.py --mode full-context --target gemma31b-w4 \
  --base-url http://localhost:8000/v1 --dataset-path "$INPUTS/datasets/ShareGPT_V3_unfiltered_cleaned_split.json" \
  --contexts 16384,32768 --output-tokens 512 --concurrency 16 \
  --gpus 1,3 --device-pci 0000:64:00.0,0000:a6:00.0 --serving-config serving.json \
  --wall-budget 14400 --timeout 10800 --stall-timeout 1800 --retrieval --out results/context.json
```

Set the GPU identifiers to the serving devices on your machine.
Run the client on the serving host with access to its kernel journal, or pass an append-only copy with `--kernel-log`.
A missing device check yields insufficient capacity evidence.
The endpoint must expose streaming completions, token IDs, final usage, model information, health and vLLM metrics.
The optional serving JSON records operator-supplied settings such as `{"weights":"INT4","activations":"BF16","kv_cache":"FP8 E4M3","tp":2}`.
Include the model revision, image digest, launch arguments, KV budget and cache state when comparing deployments.

The JSON, Markdown and CSV report completion, full-length concurrent capacity and joint latency separately.
A capacity pass requires exact per-user token counts, overlapping decode for the requested users, zero preemptions and healthy serving devices and endpoint.
The joint latency fraction uses planned requests as its denominator and the thresholds in `config/spec.yaml`.
Retrieval adds three independent scored requests with a record near the beginning, middle or end of the prompt.
Their latency is excluded from the capacity burst.

Each trial has its own evidence directory beside the output JSON.
Regenerate a combined table from saved runs with `python3 bench/llm_report.py --out results/llm-summary results/context.json results/public_model_sharegpt.json`.
The native client flushes request events as it receives them.
Use the final request states and last scheduler sample to distinguish failures, interruptions, active requests and queued requests.
The public vLLM client retains its command, raw detailed result, logs and sampled server counters.
If that external client stops before writing a result, its request-level counts are unknown.
Server counters can include warmups and other traffic on a shared endpoint.

Set a total wall budget and a separate stall timeout when runtime matters.
The next-level estimate uses the last measured duration, user count and, for long prompts, the square of context length.
Treat that estimate as a scheduling heuristic.
A hard time limit also applies to the first level.
Increase the stall timeout for long prefills on servers that expose counters infrequently.

### Matched repetitions

Use one burst for a capacity observation and repeated pairs for performance comparisons.
For example, create `baseline.json` and `candidate.json` with deployment arguments such as `["--base-url","http://localhost:8000/v1","--serving-config","baseline-serving.json"]`.
Start both servers before running the comparison.
Control or record cache state between trials.

```bash
python3 bench/matched_runs.py --pairs 6 --seed 100 --baseline baseline.json --candidate candidate.json \
  --out-dir results/comparison-01 -- --mode full-context --contexts 16384 --output-tokens 512 \
  --concurrency 16 --target gemma31b-w4 --dataset-path "$INPUTS/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"
```

Supply each deployment's device PCI addresses in its argument file for full-context qualification.
The runner alternates deployment order, matches seeds within each pair, and writes an individual result for each burst plus a combined Markdown table and CSV.
It finishes the current pair and stops after a failed run.
Use the paired analysis above to calculate the median difference and its interval.

## Web app

The same benchmarks from a browser: pick what to run, watch it live, and see cost, speed and
quality side by side. The app wraps the scripts (it starts `bench/*.py` as background jobs and
reads the JSON they write), so its numbers are the command line's numbers.

```bash
export DATA_ROOT=/data
scripts/run_app.sh                                   # http://127.0.0.1:8000
BENCH_HOST=0.0.0.0 scripts/run_app.sh                # reachable from other machines
```

The first start prints a **setup code**. Open the app, enter the code and create the admin
account. `scripts/run_app.sh` needs Node.js 20+ once, to build the UI in `web/`.

**One app per server.** Install the app on the GPU server it benchmarks (one server may have
several GPUs). Every run started from the app is priced as that server: `BENCH_MACHINE`, else
the `spec.yaml` machine whose `hosts` match the hostname, else `default_machine`.

| Page | What it does |
| --- | --- |
| **Run** | Tick workload x model cells, quick or full, 1 or 3 repeats, history compaction on/off, serving options (max context, prefix cache, KV cache FP8, batch size) and load levels. Shows the estimated duration, then live progress and logs, with Cancel. |
| **Benchmark data** | Per workload: datasets, source and licence, record counts and sample records (audio player, page images, prompts). |
| **Results** | Cost per unit, per student-day and per student-month at a utilization and $/GPU-hour you can change; latency p50 / p95 / p99 / mean / max at every load level; each operating point against its latency target. |
| **Detailed results** | Sample model outputs per workload, side by side across models; ASR error rates per language; the setup needed to repeat the run. |
| **Run history** | Every run, including ones made on the command line. Mark a baseline (one per model per machine); tick two runs to compare. |
| **Compare** | Two runs side by side: the change in cost, speed and quality, and what differed in their setup. |
| **Machine** | Machine check (GPUs, driver, disk, hardware tier), the first-run steps (`00`-`02` and the inputs build) as buttons with live logs, and $/GPU-hour per machine. |
| **Users** | Admin only: accounts, and who may start runs or see the research-only datasets. |

**Jobs and GPUs.** A job waits until every GPU it needs is free, so two runs never share a GPU.
Cancel stops the benchmark and the model servers it started. Jobs keep running if the app restarts.

**Run plans.** A plan is a small YAML file (`plans/`): a grid of workloads against models plus
the options above. Save one from the Run page, or run one without the app:

```bash
source scripts/env.sh
$VENVS/bench/bin/python -m app.plan_run plans/quick.yaml --machine mybox
```

`plans/quick.yaml` and `plans/full.yaml` run exactly what `QUICK=1 scripts/run_all.sh` and
`scripts/run_all.sh` run. `plans/baseline-tutor.yaml` is the three-repeat tutor baseline.

**History compaction.** On by default: when a tutor session's prompt would pass the profile's
`compact_at_tokens`, its history is replaced by a summary. Set `compaction: false` in a plan
(or "off" on the Run page) to keep the whole session instead; the history then resets when a
session ends (`turns_per_session`). The plan check refuses a no-compaction run whose longest
session doesn't fit `serving.max_model_len` (default 40,960; the Master Plan session needs
~42,600), so raise that with it.

**Baselines.** One per model per machine: the run's tutor LLM(s), or its other models if it has
no LLM, on its machine. "vs baseline" and the savings ledger compare each run with the baseline
of its own group; demo runs form their own groups.

**Demo engine.** `engine: demo` (or "Demo (no GPU)" on the Run page) uses the mock model server
and stored cn14 results from `tests/`. It needs no GPU and takes ~2 minutes; use it to try the
app. Its numbers are not measurements, and every page labels them as demo.

**Permissions.** Signing in lets you view results. Starting runs and seeing datasets are separate
permissions: accounts on an email domain listed in `BENCH_EMPLOYEE_DOMAINS` have both by default,
and an admin can grant or remove either for any account on the Users page.

**Google sign-in.** Optional, next to email + password. Create an OAuth client (type "Web
application") in Google Cloud, with the redirect URI `<BENCH_PUBLIC_URL>/api/auth/google/callback`,
then set `BENCH_GOOGLE_CLIENT_ID`, `BENCH_GOOGLE_CLIENT_SECRET` and `BENCH_PUBLIC_URL` (keep the
secret in the server's environment or secret store, never in this repo). A Google Workspace
account on a domain in `BENCH_GOOGLE_DOMAINS` (default: `BENCH_EMPLOYEE_DOMAINS`) gets an
account on first sign-in; anyone else needs an account an admin added first (leave the password
blank to make it Google-only). The first admin is still created with the setup code.
Each account is bound to one Google account (Google's account id, `sub`), not to its email
address. The first Google sign-in links an existing account only when Google vouches for the
address: a Gmail address or a Google Workspace account. Anyone else signs in with their
password. After that only the linked Google account can sign in to it with Google. If a
person's Google account really changes, an admin uses **unlink Google** on the Users page, and
their next Google sign-in links again.

**Settings** (environment variables for `scripts/run_app.sh`): `BENCH_HOST`, `BENCH_PORT`,
`BENCH_MACHINE`, `BENCH_EMPLOYEE_DOMAINS`, `BENCH_COOKIE_SECURE=1` (when served over HTTPS),
`BENCH_RESULTS`, `BENCH_PLANS`, and the Google sign-in ones above. Put the app behind HTTPS
before exposing it beyond a trusted network.

**Develop the UI:** `scripts/run_app.sh` in one shell, `cd web && npm run dev` in another
(http://localhost:5173, API calls are forwarded to port 8000). Test without a GPU:
`python tests/test_app.py`, `python tests/test_nightly.py`, `python tests/test_scheduling.py`,
`python tests/test_tutor_judge.py` and `cd web && npm test`. They use their own temporary data
folder and run index, whatever `scripts/env.sh` exported.

### Tutor quality: the judge model

`bench/tutor_judge.py` has the tutor model answer a set of test conversations, then a judge
model scores each reply against the rubric in `config/judge.yaml`. The run's score (0-1) shows
in the Quality table on **Results**, in **Compare**, and next to the sample replies on
**Detailed results**. A floor for it is `quality_floors.tutor_judge_min` in `config/spec.yaml`.

- **Rubric:** `config/judge.yaml` is a **draft**. The rubric, the test conversations and the judge
  model are still to be defined by the team; until then a score only shows the plumbing works.
- **Test conversations:** `$INPUTS/tutor_judge/conversations.jsonl`, one JSON object per line
  (`{"id": ..., "messages": [...]}`), each ending on a student message. They are not in this repo.
- **Judge model:** any OpenAI-compatible server. Set `JUDGE_BASE_URL` and `JUDGE_MODEL` (and
  `JUDGE_API_KEY` if it needs one) in the server's environment, never in a file here.
- **From the app:** set "Judge the tutor's replies" to on, on the **Run** page (or `judge: true`
  in a run plan). The demo engine skips this step: it has no real judge model.

TTS intelligibility (`bench/tts_intelligibility.py`) also shows in the Quality table when its
output is written to `<run folder>/tts_intelligibility/`.

### Nightly run with alerts

`scripts/nightly.sh` runs one plan (default `plans/nightly.yaml`, about 30 minutes), then checks
the result. It sends one message to the alert channel when the run failed, a tutor line had no
load level that met its targets, a line missed its latency target, a quality number is on the
wrong side of its floor, or the cost per student-month rose against the baseline by more than
`nightly.max_cost_increase` in `config/spec.yaml` (default 10%). Costs are compared only when
both reports cover the same workloads, as on the History and Results pages. The run is priced
like one started from the app: as this server's machine (`BENCH_MACHINE`, else `config/spec.yaml`)
at the price saved on the Machine page.

```bash
# crontab on the benchmark server: every night at 01:00
0 1 * * *  cd /path/to/proximal-benchmarking && DATA_ROOT=/data scripts/nightly.sh >> /data/tokenfactory/nightly.log 2>&1
```

Set `BENCH_ALERT_WEBHOOK` to the alert channel's incoming-webhook address (Slack, Teams and
Google Chat accept the format). The address is a secret: keep it in the server's environment,
not in this repo. Without it the message is only written to the log.

The nightly run is in the web app's run index from the moment it starts:

- The **Run** page lists it under "Active runs on this server" and **History** shows it as
  running, both marked `nightly`.
- **Cancel** on either page (or on its run page) stops it; the alert then says the run ended as
  cancelled.
- A run started from the app while it is going waits in the queue for the GPUs and model
  servers it holds, and the Run page asks for confirmation before starting a run when another
  is active.
- The nightly run is skipped, with a message, when another run is already queued or running.
  The check and the start are one step, so a run started from the app at the same moment
  can't take its GPUs.

For this, run it as the same OS user as the web app, with the same `BENCH_MACHINE`,
`BENCH_RESULTS` and `BENCH_DB`.

---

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
$VENVS/vllm/bin/python bench/cost_report.py --results results/<machine>-<date-time>                 # after editing config
$VENVS/vllm/bin/python bench/cost_report.py --results results/<machine>-<date-time> --machine mybox
$VENVS/vllm/bin/python bench/cost_report.py --results results/<machine>-<date-time> --usd-per-gpu-hour 0.35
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

| Path | What it does |
| --- | --- |
| `config/spec.yaml` | student-day volumes, machine prices, utilization, latency targets, hosted prices |
| `config/llm_targets.yaml` | the LLMs to benchmark, the Socratic session shape, public-benchmark levels |
| `scripts/env.sh` | folder layout and settings; source it in every shell |
| `scripts/00_prep_machine.sh` … `02_setup_bodhan_envs.sh` | one-time setup (steps 4–7) |
| `scripts/serve_llm.sh`, `smoke_llm.sh`, `smoke_bodhan.sh` | start/stop model servers; quick checks |
| `scripts/run_all.sh` | runs every benchmark, then the report |
| `bench/llm_sessions.py` | Socratic sessions: concurrent students sharing one system prompt, with history |
| `bench/standard_bench.py` | public benchmark: `vllm bench serve` on ShareGPT |
| `bench/tts_bench.py`, `asr_bench.py`, `ocr_bench.py` | the Bodhan benchmarks |
| `bench/cost_report.py`, `html_report.py` | results → `report.html` / `report.md` / `report.json` |
| `bench/prep_public_inputs.py` | builds ASR recordings and OCR pages from public datasets |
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
"$VENVS/asr/bin/python" bench/served_asr.py --device "$GPU_BACKEND" --gpu 0 \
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
"$VENVS/bench/bin/python" bench/compare_llm.py "results/VLLM-RUN" "results/LLM-SCALER-RUN"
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
