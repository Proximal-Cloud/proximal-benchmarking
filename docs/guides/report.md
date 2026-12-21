# [Decision] for [workload] on [deployment]

**[Adopt, hold or retest] [configuration] at [load] under [policy and version].**
[State the gain over the baseline, the main uncertainty and the condition that would change the decision.]

Study [ID] · Evidence through [UTC date] · Owner [team] · Review after [trigger]

## What changed

[Name the one variable under test, or list the reasons this is only a comparison of deployments.]
[State the expected traffic, latency limits, maximum error share, quality floor, test duration and stop rule.]

| Deployment and load | Trials passed / attempted | Work on time / issued | On time per min | p95 delay, s | Quality, unit | Cost per 1,000 on time, USD | Evidence ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline | | | | | | | |
| Candidate | | | | | | | |
| First missed load | | | | | | | |

Name the delay and work unit in the header.
Report unavailable values as unknown and explain each exclusion.
Keep planned, issued, completed, failed, cancelled and unstarted counts in the linked CSV.
For fixed plans, also show passes divided by planned work.
Report each repeat and the range.
For multi-turn workloads, also report the worst client’s on-time count and total turns.
Compare its first-token and end-to-end times with the other clients.
Use matched differences with intervals when supported.

## Which load to serve

[Show throughput and tail latency at every tested load, with target lines and failed loads visible.]
[Name the selection metric and distinguish the highest passing load, peak throughput and selected load.]
[Report time at load, restarts, resets, pauses, peak memory and recovery time.]

Keep the relevant row below and replace it with the measurements.

| Workload | Capacity and experience | Quality and coverage |
| --- | --- | --- |
| Tutor | Output tokens/s across all cards, median stream rate, p95 first token and time per subsequent token, joint on-time turns/min | Normal-stop answer checks, rubric version, scored count and input/output length distribution |
| ASR | Input audio seconds/s, p95 upload-to-final including queue, late clips | Pooled word and character edits over reference totals, entity errors, languages and unique clips |
| TTS | Valid audio seconds/s, p95 audible start, stalls, cutoffs and live passes/planned | Waveform validity, intelligibility and listening sample. Label token-only estimates separately. |
| OCR | Completed pages/s, p95 page latency, missing pages and regions | Region and full-page scores separately, reference counts, language, print or handwriting |

## What it costs

Record source, date, currency, devices charged, price per hour, productive utilization and monthly volume.
Show the measured cost basis and the planning scenario separately.

- Measured GPU cost per 1,000 on-time units = GPU-hours in the same window × price per GPU-hour × 1,000 ÷ on-time units.
  Label startup, warmup and drain accounting.
  State when no units passed.
- Projected monthly GPU cost per student = GPU-seconds per student-day × days × hourly GPU price ÷ (3,600 × utilization).
  Include every required workload or label the amount as partial.
- If quality is scored on a different sample, report it separately.
  Claim cost per correct, on-time unit only when both properties were checked on the same units.

## How to reproduce the decision

Link the sanitized manifest, per-load CSV, replay commands, report source and private evidence ID.
Record code, model, tokenizer, runtime, driver, precision, hardware placement, cache state and input digests.
Include arrival process, concurrency, batch cap, seed, time window, warmup, drain, stopping and scoring rules.
Identify estimates, missing data, fallback inputs, concurrent jobs and deviations from the plan.

## What to test next

[Name the uncertainty that could reverse the decision.]
[Specify the smallest test, required improvement, GPU-hour budget and stop condition.]

## What enterprise reports publish

| Primary source | Format and emphasis | Adopt here |
| --- | --- | --- |
| [MLCommons MLPerf Inference Datacenter](https://mlcommons.org/benchmarks/inference-datacenter/) | Standard scenarios, quality requirements, system rows, downloadable XLSX, supplemental PDF and links to implementation details. | Separate offline throughput from interactive capacity. Identify the entire deployment. Label board telemetry separately from wall power. |
| [AWS SageMaker G7, G5 and G6 study](https://aws.amazon.com/blogs/machine-learning/benchmarking-small-llm-inference-on-sagemaker-ai-g7-vs-g5-and-g6/) | Use-case narrative, deployment configurations, measured latency and throughput, price per million output tokens. | Lead with one decision. Show utilization, GPU count, price basis and cost per student-month beside the vendor unit. |
| [Intel Gaudi 3 performance data](https://www.intel.com/content/www/us/en/developer/platform/gaudi/model-performance.html) | Filterable throughput table keyed by precision, token lengths, accelerator count and batch. | Make these fields explicit. Separate server batch size from concurrent users. |
| [NVIDIA ASR](https://docs.nvidia.com/nim/speech/latest/reference/performances/asr/performance.html) and [TTS](https://docs.nvidia.com/nim/speech/latest/reference/performances/tts/performance.html) | Per-stream-count tables, audio throughput and latency. ASR separates streaming and offline tests. TTS separates first and subsequent chunks. | Add audible start, stall count, language coverage and transcript error beside the speed results. |
| [AMD MI300X validation](https://rocm.docs.amd.com/en/docs-6.2.0/how-to/performance-validation/mi300x/vllm-benchmark.html) | Versioned environment, executable examples and separate latency and throughput CSV outputs. | Ship tested commands, resolved settings and machine-readable results for each study. |

MLPerf is a benchmark standard.
The vendor examples use different formats and measures.
Use their reporting practices without claiming MLPerf compliance.
