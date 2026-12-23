# Comparing benchmark runs

Choose the workload, target, load levels, and stop condition before collecting results.
Use a fresh output directory per trial and record the model and tokenizer revisions, engine image, physical devices, and any shared workloads.
Start each engine afresh, replay the same inputs and seed within each pair, and alternate which engine runs first.

The public LLM test saturates each concurrency level by default.
Set `PUBLIC_REQUEST_RATE=5` with `scripts/run_all.sh` or pass `--request-rate 5` to `bench/workloads/llm/standard.py` to offer five requests per second with the same concurrency cap.
Repeat at increasing rates to find where latency increases or completions fall behind.
The tutoring test models users who wait for each reply before issuing the next turn.

The **Run evidence** table gives the counts, duration, stop reason, and observed status for each measured cohort.
Qualification applies to the recorded criteria and observation window.
For tutoring, at least 95% of issued turns must meet both latency targets and fewer than 1% may fail.
Drained requests belong to the window in which they started.
The result JSON retains their session, attempt, timestamps, outcome, and token counts.
Older tutoring files remain available in the detailed report and need a new run to qualify for cost totals.

For [ASR](../workloads/asr.md), read WER and CER alongside the language counts and unique source clips.
For [OCR](../workloads/ocr.md), the service check covers page completion and latency.
Use labeled pages to measure recognition quality and export predictions for standard scoring.
For [TTS](../workloads/tts.md), the HF runner measures generated waveforms.
The batched runner estimates audio length from tokens.
Use the same held-out quality set when comparing models or quantization settings.

Compare independent pairs at one load level with the following command.
Repeat `--pair` for each pair, keeping the baseline first even when it ran second.

```bash
python3 -m bench.reporting.paired --level 'concurrency 2' --metric joint_passes_per_min \
  --pair results/a1/socratic_model.json results/b1/socratic_model.json \
  --pair results/a2/socratic_model.json results/b2/socratic_model.json
```

The comparison prints every pair and the median within-pair difference.
With at least six independent pairs it also gives a distribution-free 95% interval for the median difference.
Six pairs can still give a wide interval.
For a stability claim, fix the exposure in advance and keep stopped runs, elapsed time, and recovery logs alongside completed runs.

## Full-context capacity and retrieval

Run the client against an existing, dedicated vLLM endpoint.
Each user receives an independent ShareGPT history with exactly the requested number of prompt and output tokens.
The client uses the endpoint's tokenizer.
For example, this command tests 16,384 and 32,768 tokens per user, with 512 output tokens included in each limit.

```bash
python3 -m bench.workloads.llm.standard --mode full-context --target gemma31b-w4 \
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
Regenerate a combined table from saved runs with `python3 -m bench.reporting.llm --out results/llm-summary results/context.json results/public_model_sharegpt.json`.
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

## Matched repetitions

Use one burst for a capacity observation and repeated pairs for performance comparisons.
For example, create `baseline.json` and `candidate.json` with deployment arguments such as `["--base-url","http://localhost:8000/v1","--serving-config","baseline-serving.json"]`.
Start both servers before running the comparison.
Control or record cache state between trials.

```bash
python3 -m bench.execution.matched --pairs 6 --seed 100 --baseline baseline.json --candidate candidate.json \
  --out-dir results/comparison-01 -- --mode full-context --contexts 16384 --output-tokens 512 \
  --concurrency 16 --target gemma31b-w4 --dataset-path "$INPUTS/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"
```

Supply each deployment's device PCI addresses in its argument file for full-context qualification.
The runner alternates deployment order, matches seeds within each pair, and writes an individual result for each burst plus a combined Markdown table and CSV.
It finishes the current pair and stops after a failed run.
Use the paired analysis above to calculate the median difference and its interval.
