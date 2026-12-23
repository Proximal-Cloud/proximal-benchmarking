# Proximal benchmarking

Measure how much it costs to serve one student-day of AI tutoring on your GPUs.
Compare response times, throughput and quality across models and machines.
Reprice a saved run or change a latency target without running inference again.

## Start here

| Goal | Guide |
| --- | --- |
| Try the workflow without a GPU | [CPU demo](guides/methods.md#run-a-cpu-demo) and [demo plan](../plans/demo.yaml) |
| Prepare a GPU machine and run a benchmark | [Requirements](guides/getting-started.md#what-you-need), [setup](guides/getting-started.md#step-by-step) and [troubleshooting](guides/getting-started.md#troubleshooting) |
| Run a plan and publish its results | [Read-only dashboard](guides/web.md), [quick plan](../plans/quick.yaml) and [full plan](../plans/full.yaml) |
| Compare configurations | [Controlled trials](guides/comparisons.md), [offline scoring](guides/methods.md) and [ATIF v2 trajectories](guides/methods.md#atif-v2-trajectories) |
| Choose hardware | [Decision table](reports/comparison/README.md#page-12), [report library](reports/README.md) and [glossary](reference/glossary.md) |
| Prepare a report | [Report template and enterprise examples](guides/report.md) |

## Workloads and data

Start with [models and datasets](datasets/README.md) to check input sources and licenses.
Use the same inputs and quality criteria for each configuration.

- [LLM tutoring, public traffic and long contexts](workloads/llm.md)
- [ASR concurrency and transcription accuracy](workloads/asr.md)
- [TTS waveform delivery and intelligibility](workloads/tts.md)
- [OCR throughput and recognition quality](workloads/ocr.md)
- [Bodhan evaluation datasets](datasets/bodhan.md) and [quality results](reports/bodhan/README.md)

## Hardware and evidence

Compare the [Adani L40S](reports/adani-l40s/README.md), [C-DAC A100](reports/cdac-a100/README.md) and [Intel B70](reports/intel-b70/README.md) measurements.
Check the workload, latency limit and quality coverage before using a capacity number.
For repeat runs, use the [C-DAC reproduction guide](reports/cdac-a100/reproduction.md) or [Intel B70 profiles](hardware/intel-b70/README.md).

Keep reports for publication in the [report library](reports/README.md).
Keep raw results, model outputs and generated studies in private storage outside Git.

## Development

See the [dashboard design](reference/r2-dashboard.md) and [execution order](reference/r2-dashboard.md#implementation-and-execution-order).
Start the [local Worker and mock R2](guides/web.md#run-the-complete-local-cloudflare-stack) for development.
Use a [Worker snapshot](guides/web.md#release-a-snapshot-without-r2) for a hosted release before R2 activation.

Use the [repository map](reference/repository.md) and [benchmark package guide](../bench/README.md) to find the code.
Review [open decisions](reference/decisions.md) and [verification steps](guides/methods.md#verify-a-change) before changing how a run is scored.

## What a student-day includes

[config/spec.yaml](../config/spec.yaml) defines the daily workload and prices.

| Line | Daily volume | Model benchmarked |
| --- | --- | --- |
| 1. ASR (speech to text) | 10 min of audio | Bodhan Indic-Transcribe-core |
| 2. TTS (text to speech) | 10 min of audio | Bodhan Indic-Speak |
| 3. OCR | 10 pages | Bodhan IndicOCR |
| 4. Tutor LLM | 2M cached + 100K new input + 100K output tokens | Gemma 4 31B (4-bit) |

The report converts throughput to **GPU-seconds per unit** and applies the configured hourly GPU price.
It compares the result with hosted API prices and a target of $2 per student per month.
You can [change the price](guides/getting-started.md#reprice-or-rebuild-a-report-without-re-running) without another benchmark run.
