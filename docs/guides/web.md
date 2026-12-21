# Web app

Use the browser to select benchmarks, watch progress and compare cost, speed and quality.
The app runs the same Python modules as the command line.
It reads the JSON files that those modules write.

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

## Inspect a trajectory

Open **Results** and select a run.
In **Inference trajectories**, choose a benchmark.
The table shows up to 20 steps per page.
It shows only outcomes and numeric metrics.
Use **Previous** and **Next** to inspect more steps.
The first load is 1 in the table and 0 in the [ATIF manifest](../methods.md#atif-v2-trajectories).
Older runs and stored demo fixtures without request evidence have no trajectory table.

## Tutor quality: the judge model

`bench/workloads/llm/judge.py` has the tutor model answer a set of test conversations, then a judge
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

TTS intelligibility (`bench/workloads/tts/intelligibility.py`) also shows in the Quality table when its
output is written to `<run folder>/tts_intelligibility/`.

## Nightly run with alerts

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
