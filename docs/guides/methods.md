# Score and compare saved benchmarks

## Run a CPU demo

Run these commands from the repository root in a fresh Python 3.13 environment.
The demo uses mock responses and stored media results.
Use a new directory for each study.

```sh
python -m pip install -r requirements-app.txt
python -m app.plan_run plans/demo.yaml --out results/demo
python -m bench.reporting.study results/demo/socratic_*.json --out results/example-60 --tpot-ms 60 --usd-per-gpu-hour 0.20
python -m bench.reporting.study results/demo/socratic_*.json --out results/example-80 --tpot-ms 80 --usd-per-gpu-hour 0.20
```

Open `report.html` in each study directory.
Demo data can check the workflow only.
Use saved tutoring, served ASR, live TTS waveform or OCR result JSON files for a measured study.
A run folder's `report.json` contains the cost summary.
The study command takes individual workload files.
For a complete replay of the Intel sweep, add `--ledger docs/reports/intel-b70/data/intel-serving.csv`.
This lists all faults for the selected workloads separately from the completed loads.
Only supply a ledger for the same study.

## Repeat the B70 tutoring study

The [Intel trial ledger](../reports/intel-b70/data/intel-serving.csv) covers completed and interrupted trials.
For the December 15 archive, point this command at the directory that contains the `trial-NNN-llm` directories.
Use the original tree or the extracted audit.
The example uses a hypothetical GPU price.

```sh
python scripts/replay_intel.py "$TRIAL_ROOT" --out results/b70-replay --usd-per-gpu-hour 0.23
```

| Per-token limit | Passing loads out of 61 | Passing loads where a client missed every turn |
| --- | ---: | ---: |
| 60 ms | 51 | 9 |
| 80 ms | 58 | 0 |

Both calculations include the same 20,600 issued turns.
Trials 2 and 8 remain in the fault list.
In trial 115 at 23 clients, 2,419 of 2,530 turns passed at 60 ms.
One client passed zero of 110 turns.
Use this observation to review the service target before buying capacity.

## Read the evidence

Each new trial records its policy and stop condition.
Use the run, trial, load and request identifiers to trace a measurement.
Treat unavailable revisions and missing timestamps as unknown.
Use the tutoring journal to reconcile started and finished requests after a crash.
An unfinished request is a reliability observation.
By default a timeout ends the attempt.
Use `--request-timeout SECONDS` to set the tutor request limit (default 1,800 seconds).
With `--retry-timeouts`, the default is 60 seconds or half the measurement window, whichever is shorter.
Set a limit shorter than the window to allow a retry.
The client retries a timed-out turn once while the load is active.
It records both attempts and links the retry to the first request.
It starts no retries during drain.

```sh
python -c 'import sys, collections, bench.evidence.journal as j
print(collections.Counter(r["outcome"] for r in j.reconcile(sys.argv[1])))' results/demo/socratic_*.jsonl
```

The timing log excludes conversation text.
Keep raw result files private because other files can include sample inputs and replies.
Review identifiers and metadata before sharing any study.

| File | What to check |
| --- | --- |
| `manifest.json` | Source hashes, policy, scorer version, per-client metrics and selected loads |
| `loads.csv` | One row per load with timing, coverage and units |
| `report.md` and `report.html` | Timing verdicts, operating points and price basis |

A study preserves the source files.
Repeat with a new hourly price to test a pricing assumption.
To rebuild the monthly student budget, use the [cost report commands](getting-started.md#reprice-or-rebuild-a-report-without-re-running) on a copy of the original run.

## Interpret the result

For tutoring, both limits must pass on the same turn.
The configured rule requires at least 95% of issued turns on time and fewer than 1% errors.
Timeouts count against the pass fraction.
The first-token limit is 3 seconds.
Keep the historical 60 ms per token and the configured 80 ms separate.
A percentile summary alone cannot establish joint success.

Check the largest passing load, peak output, best qualified on-time rate and cost selection separately.
The tutor cost selection uses the highest qualified aggregate output rate within a sweep.
Cost per 1,000 on-time turns uses card count times measured seconds times the hourly price times 1,000 divided by 3,600 and by on-time turns.
A zero denominator leaves this value unknown.
Review the lowest client pass fraction even if the aggregate passes.

Use upload-to-transcript latency for served ASR and audible start plus playback checks for live TTS.
Report unstarted and failed requests separately.
Keep region character error distinct from whole-page accuracy.
Review output quality independently of latency.

Compare runs with matching inputs, workloads, settings, policies and quality coverage.
Cost comparisons need the current protocol version and recorded input hashes or a complete synthetic input definition.
Older reports remain readable.
Rebuild them from the original results if those results contain all required settings.
The public benchmark records the planned prompt count at each concurrency and the warm-up cap.
Paired runs must match input identities, load settings and output length controls.
Use the same seed within each pair and vary it across independent pairs.
History, Compare and nightly alerts use the baseline price, billing period and utilization for compatible versioned runs.
Changes below 1% have no winner.
A partial cost only covers the included workloads.
Keep excluded workloads visible when reviewing the monthly target.

## Regrade approved tutor replies

Use the [judge setup](web.md#tutor-quality-the-judge-model) and an approved conversation set.
Set `JUDGE_REVISION` when it is known.
Supply `--judge-cost-usd` only when the invocation cost is known.
Use a restricted directory outside the web app's results tree and outside Git.
The first command creates the private reply file exclusively with mode 0600.
The second calls only the judge.

```sh
python -m bench.workloads.llm.judge --target gemma31b-w4 --save-replies "$PRIVATE_DIR/replies.json" --out results/grades-v1.json
python -m bench.workloads.llm.judge --target gemma31b-w4 --regrade "$PRIVATE_DIR/replies.json" --rubric judge.yaml --out results/grades-v2.json
```

Keep the same target and conversations.
Check failed grades, rubric hash, judge revision and cost before using a quality score.
Follow the [retention decision](../reference/decisions.md) for deletion.

## ATIF v2 trajectories

Each inference benchmark publishes [ATIF v2](https://atif.harborframework.com/spec/v2.0) after measurement.
The benchmark client and the app require Python 3.12 or later and install the pinned SDK.
For an existing machine, update the benchmark environment from the repository root.

```sh
source scripts/env.sh
uv pip install --python "$VENVS/bench/bin/python" -r requirements-atif.txt
```

Separate model environments can keep Python 3.11.
Workers that cannot load the SDK use the benchmark interpreter for the export.
The exporter validates both files before it publishes the directory.
If validation fails, the benchmark command fails and keeps the native result for diagnosis.

Find the trial ID in `run.id` in the workload result.
Look under `traces/<trial-id>/` beside that result.

| File | Contents |
| --- | --- |
| `events.atif-e.jsonl` | Redacted events reconstructed after the run |
| `trajectories.atif.jsonl` | Consolidated trajectories for interchange |
| `manifest.json` | Schema, trajectory and step counts, export seconds, unavailable load indices and any supplied judge cost |

Keep the original result, request journal and device logs for scoring and crash recovery.
Export time is outside the measured window.
The native files can contain private content.
Review the model identifiers and metadata before sharing any trace.

| Workload | Trace coverage |
| --- | --- |
| Tutoring | One trajectory per simulated student and load, with measured attempts and retry links |
| ShareGPT and random prompts | Individual calls when the client provides consistent timing and token arrays |
| Full context | Issued burst requests and recorded retrieval probes |
| Tutor judge | Tutor and judge calls grouped by conversation. Regrading records only the new judge calls. |
| ASR | Upload attempts or individual latency trials. Batch throughput stays in the native result. |
| TTS | Measured streams, waveform requests and individual synthesis calls. Intelligibility records each uncached transcription. |
| OCR and Bodhan evaluation | Recorded page or item attempts, including available quality counts |

The `com.proximal.benchmark` extension carries load indices, outcome, timing and workload metrics.
Media steps use source `system` and extension metrics so that they contribute zero LLM calls.
Missing costs stay unknown.
A whole-run judge cost stays in the manifest.
When the original request clock is missing, `timestamp_basis=export` identifies the export timestamp.
Use the recorded duration for latency.
Load indices in the manifest start at zero.
If a load has no request evidence, the manifest lists it under `unavailable`.
A trial with no recorded steps contains only the manifest.
Replaying an aggregate report cannot recover its individual calls.

To re-export a saved result, keep its original request files beside it and choose a new output directory.

```sh
python -m bench.evidence.atif results/demo/socratic_gemma31b-w4.json --result --out results/replayed-trace
```

### Export an agent call ledger

Use an actual call ledger or the [synthetic fixture](../../tests/fixtures/agent/session.json).
Use public opaque identifiers.
Exclude prompts, completions and credentials.
Give each attempt a unique ID and link a retry to an earlier call.
Input totals include cached tokens and output totals include reasoning tokens.

```sh
python -m bench.evidence.atif tests/fixtures/agent/session.json --out results/agent-example
```

The adapter validates the event stream and consolidated trajectory with the [ATIF v2 SDK](https://atif.harborframework.com/spec/v2.0).
It does not infer missing helper calls from an aggregate benchmark.

## Verify a change

```sh
python -m pip install numpy -r requirements-app.txt
python -m unittest discover -s tests
bash tests/test_end_to_end.sh
npm --prefix web ci
npm --prefix web test
npm --prefix web run build
bash tests/check_image.sh
```

The image check needs Docker and tests the committed revision.
The other checks use CPU and local mock servers.
