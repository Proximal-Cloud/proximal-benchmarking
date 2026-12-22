# Benchmark glossary

16 December 2026 · Adani L40S, C-DAC A100 and Intel Arc Pro B70

[Search the interactive guide](glossary.html) · [Read the PDF](glossary.pdf) · [A–Z index](#lookup) · [Evidence key](#evidence)

Start with the first four topics to learn how to read results.
Each example gives the conditions and limits of the measurement.
All total rates combine the clients and GPUs used in one run.

**Essentials**

- [Read a benchmark result](#topic-2)
- [Hardware and software](#topic-3)
- [Load and repeatability](#topic-4)
- [Percentiles and pass rules](#topic-5)

**LLM**

- [Models and token budgets](#topic-6)
- [Precision and kernels](#topic-7)
- [Precision controls in practice](#topic-8)
- [Cache and conversation history](#topic-9)
- [Scheduler and concurrency](#topic-10)
- [Memory and host tuning](#topic-11)
- [Graphs and execution modes](#topic-12)
- [Parallelism and scaling](#topic-13)
- [Timing a tutoring turn](#topic-14)

**OCR**

- [From a page to words](#topic-15)
- [Text errors and coverage](#topic-16)
- [Page speed and output limits](#topic-17)

**TTS**

- [Speech tokens and sound](#topic-18)
- [When a listener hears speech](#topic-19)
- [Streaming controls and speed](#topic-20)
- [Speech quality and validity](#topic-21)

**ASR**

- [Speech recognition and batching](#topic-22)
- [Why a longer wait helped](#topic-23)
- [Word errors and task success](#topic-24)

**Diagnostics**

- [GPU activity and memory traffic](#topic-25)
- [Resets and failure evidence](#topic-26)

**Planning**

- [From capacity to cost](#topic-27)
- [Which result should I quote?](#topic-28)

<a id="lookup"></a>

## A–Z index

**Flags and symbols**

[31B](#def-6-1) · [--batch-size](#def-22-3) · [--batch-wait-ms](#def-22-4) · [--buffer-s](#def-20-3) · [--enforce-eager](#def-12-1) · [--flush-frames](#def-20-2) · [--gpu-memory-utilization](#def-11-2) · [--kv-cache-dtype](#def-8-1) · [--kv-cache-memory-bytes](#def-11-2) · [--lookahead-frames](#def-20-2) · [--max-model-len](#def-6-4) · [--max-num-batched-tokens](#def-10-3) · [--max-num-seqs](#def-10-2) · [/metrics](#def-25-1) · [--stream-interval](#def-20-1) · [--tensor-parallel-size](#def-13-1)

**A**

[A/B test](#def-4-2) · [A100](#def-3-1) · [Accelerator](#def-3-1) · [Accumulation](#def-8-3) · [After-start speed](#def-20-5) · [Aggregate rate](#def-2-1) · [Alias](#def-24-1) · [All-reduce](#def-13-4) · [ASR](#def-22-1) · [ASR judge](#def-21-3) · [ASR service](#def-22-1) · [Attention](#def-6-5) · [Audible onset](#def-19-3) · [Audible start](#def-19-3) · [Audio s/s](#def-22-2) · [Audio throughput](#def-22-2) · [Automatic prefix caching](#def-9-4) · [Average](#def-5-1)

**B**

[B70](#def-3-1) · [Baseline and candidate](#def-4-2) · [Batch formation](#def-23-3) · [Batch size](#def-22-3) · [Batch wait](#def-22-4) · [Benchmark and trial](#def-4-1) · [BF16](#def-7-2) · [Billable utilization](#def-27-4) · [Blind A/B](#def-21-5) · [Bodhan](#def-24-6) · [Bounding box](#def-15-1) · [Buffer reuse](#def-11-6) · [Buffering](#def-20-3) · [Burst and ramp](#def-4-6) · [Busy](#def-25-2)

**C**

[Cache hit](#def-9-4) · [Calibration](#def-21-4) · [Capacity](#def-2-5) · [Capture sizes](#def-12-4) · [CER](#def-16-2) · [Character error rate](#def-16-2) · [Checkpoint](#def-6-2) · [Checkpoint decoder](#def-15-4) · [Chunked prefill](#def-9-1) · [Clients](#def-2-4) · [Clip TSR](#def-24-3) · [Closed loop](#def-4-6) · [Co-load](#def-26-6) · [Codec](#def-18-3) · [Cold start](#def-4-5) · [Combined changes](#def-12-6) · [Compaction](#def-9-5) · [Compilation](#def-12-2) · [Completed](#def-5-4) · [Completion](#def-19-6) · [Completion rate](#def-5-4) · [Compute](#def-25-3) · [Concurrency](#def-2-4) · [Confidence interval](#def-4-7) · [Context window](#def-6-4) · [Continuous batching](#def-10-4) · [Copy engine](#def-25-4) · [Core dump](#def-26-2) · [Cost per month](#def-27-6) · [Coverage](#def-21-6) · [CPU](#def-3-2) · [CPU pinning](#def-11-4) · [CPU power policy](#def-11-5) · [Crop and block](#def-15-2) · [Crop batch](#def-17-2) · [CUDA](#def-3-3) · [CUDA and XPU](#def-3-3) · [CUDA graphs](#def-12-3)

**D**

[Data parallelism](#def-13-3) · [Data type](#def-7-1) · [Dataset and seed](#def-4-3) · [dBFS](#def-19-4) · [Deadline](#def-22-6) · [Deadline and late count](#def-22-6) · [Deadline miss](#def-22-6) · [Decode](#def-9-2) · [Decoder placement](#def-18-7) · [Deletion](#def-16-3) · [Denominator](#def-5-4) · [Dequantization](#def-7-4) · [devcoredump](#def-26-2) · [Device dump](#def-26-2) · [Digest](#def-4-4) · [Document sets](#def-15-7) · [Drain](#def-14-6) · [dtype](#def-7-1) · [Dynamic batching](#def-23-3)

**E**

[E2E](#def-14-5) · [Eager execution](#def-12-1) · [Edit distance](#def-16-3) · [End-to-end latency](#def-14-5) · [Engine reset](#def-26-1) · [Entity](#def-24-1) · [Entity accuracy](#def-24-2) · [EOS](#def-6-6) · [Error rate](#def-16-1) · [Exact match](#def-12-5)

**F**

[Finish reason](#def-21-1) · [First audio](#def-19-1) · [First chunk](#def-19-1) · [First token](#def-14-1) · [FLA](#def-17-4) · [Flash Linear Attention](#def-17-4) · [FLEURS](#def-22-7) · [Flush and lookahead](#def-20-2) · [FP16](#def-7-2) · [FP32](#def-7-2) · [FP32, FP16 and BF16](#def-7-2) · [FP8](#def-7-3) · [FP8 cache](#def-8-1) · [Frame](#def-18-4) · [Full-context capacity](#def-10-6)

**G**

[Gap splitting](#def-15-6) · [GB](#def-3-5) · [GB and GiB](#def-3-5) · [Gemma](#def-6-1) · [Gemma 4](#def-6-1) · [Generation limit](#def-6-6) · [GiB](#def-3-5) · [Goodput](#def-2-6) · [Governor](#def-11-5) · [GPU](#def-3-1) · [GPU busy](#def-25-2) · [GPU memory](#def-11-1) · [GPU utilization](#def-25-2) · [GPU-hour](#def-27-2) · [GPU-s](#def-27-1) · [GPU-s per unit](#def-27-1) · [GPU-second](#def-27-1) · [Graph capture](#def-12-3) · [Graph replay](#def-12-3) · [Greedy](#def-8-6) · [Greedy decoding](#def-8-6) · [Group size](#def-7-4)

**H**

[Heads](#def-6-5) · [Held-out pages](#def-17-6) · [Host](#def-3-2) · [Hosted API](#def-27-5) · [HTTP](#def-22-5) · [HTTP 429](#def-26-5) · [HTTP 429 and timeout](#def-26-5) · [Hugging Face](#def-3-6)

**I**

[In flight](#def-10-1) · [Indic-Speak](#def-18-1) · [Indic-Transcribe-Core](#def-22-1) · [IndicOCR](#def-15-3) · [Input reuse](#def-8-4) · [Insertion](#def-16-3) · [INT32](#def-8-3) · [INT4](#def-7-3) · [INT4, INT8 and FP8](#def-7-3) · [INT8](#def-7-3) · [Intelligibility](#def-21-3) · [Inter-token latency](#def-14-3) · [Interactive claim](#def-28-2) · [Interconnect](#def-3-4) · [Intersection over union](#def-16-7) · [IoU](#def-16-7) · [Isolated block](#def-15-2) · [Issued](#def-5-4) · [IT](#def-6-1) · [ITL](#def-14-3)

**J**

[Joint pass](#def-5-6) · [Joint passes/min](#def-2-7) · [Journal and UTC](#def-26-3)

**K**

[Kernel and fusion](#def-7-7) · [Kernel journal](#def-26-3) · [Kernel log](#def-26-3) · [Key and value](#def-9-3) · [kHz](#def-18-4) · [KV budget](#def-11-2) · [KV cache](#def-9-3) · [KV occupancy](#def-11-1) · [KV precision](#def-8-1)

**L**

[L40S](#def-3-1) · [Language mix](#def-24-6) · [Late count](#def-22-6) · [Latency](#def-2-3) · [Lattice](#def-24-5) · [Layers](#def-6-5) · [Layout detection](#def-15-1) · [Leading silence](#def-19-3) · [Length cap](#def-21-2) · [Length failure](#def-21-2) · [Listening comparison](#def-21-5) · [Live goodput](#def-2-6) · [Live pass](#def-20-6) · [LLM](#def-6-1) · [LLM and inference](#def-6-1) · [LLM Scaler](#def-3-6) · [Loopback](#def-22-5)

**M**

[Manifest](#def-22-7) · [Marlin](#def-7-7) · [Matched regions](#def-16-5) · [max_new_tokens](#def-17-1) · [max_tokens](#def-6-6) · [Mean and median](#def-5-1) · [Memory bandwidth](#def-25-5) · [Memory budget](#def-11-2) · [memory.total](#def-25-5) · [memory.used](#def-25-5) · [MiB](#def-3-5) · [Micro average](#def-24-4) · [MIG](#def-3-7) · [Mixed workload](#def-26-6)

**N**

[Nayana](#def-15-7) · [Nayana Natural](#def-15-7) · [Normalization](#def-16-4) · [NUMA and affinity](#def-11-4)

**O**

[OCR](#def-15-1) · [Offered load](#def-10-1) · [Offline replay](#def-23-6) · [Offload](#def-18-7) · [OI-WER](#def-24-5) · [OmniDocBench](#def-17-1) · [On-time TSR](#def-24-3) · [OOM](#def-26-4) · [Open loop](#def-4-6) · [Operating point](#def-2-5) · [Out of memory](#def-26-4) · [Output cap](#def-17-1) · [Output parity](#def-12-5) · [Overlap](#def-16-5)

**P**

[P2P](#def-13-5) · [p5](#def-5-3) · [p50](#def-5-1) · [p95](#def-5-2) · [p95 and p99](#def-5-2) · [p99](#def-5-2) · [Page CER](#def-16-6) · [Page versus region](#def-16-6) · [Pages/s](#def-17-5) · [Paired repetitions](#def-4-7) · [Parallel workers](#def-17-3) · [Parameters](#def-6-1) · [Passes per minute](#def-2-7) · [PCI address](#def-26-3) · [PCIe](#def-3-4) · [PCM16](#def-18-6) · [PCM16 and TF32](#def-18-6) · [Peer transfer](#def-13-5) · [Per million tokens](#def-27-5) · [Per user](#def-2-2) · [Per-stream speed](#def-2-2) · [Per-token scale](#def-8-2) · [Percentage points](#def-5-7) · [Pilot](#def-4-1) · [Pipeline parallelism](#def-13-2) · [Planned](#def-5-4) · [Playback end](#def-19-6) · [Playback gap](#def-19-5) · [Playback start](#def-19-2) · [Pooled WER](#def-24-4) · [Power](#def-25-6) · [Power policy](#def-11-5) · [PP](#def-13-2) · [Preallocation](#def-11-6) · [Preemption](#def-10-5) · [Prefill](#def-9-1) · [Prefix caching](#def-9-4) · [Price](#def-27-2) · [Processor](#def-15-4) · [Profile](#def-28-6) · [Prompt](#def-6-7) · [Prosody](#def-21-5) · [PyTorch](#def-3-6)

**Q**

[QAT](#def-7-5) · [Quality claim](#def-28-3) · [Quantization](#def-7-4) · [Queue delay](#def-23-1) · [Queue time](#def-23-1) · [Qwen](#def-6-1)

**R**

[RAG](#def-9-6) · [RAG and retrieval](#def-9-6) · [RAM](#def-3-2) · [Rank](#def-13-1) · [Reading order](#def-15-5) · [ReadNet](#def-22-7) · [Real-time factor](#def-20-4) · [Recognizer](#def-15-3) · [Reference box](#def-15-3) · [Reference speech](#def-21-4) · [Region](#def-15-1) · [Region CER](#def-16-6) · [Region matching](#def-16-5) · [Relative change](#def-5-7) · [Reliability claim](#def-28-4) · [Repeatability](#def-23-5) · [Replay](#def-4-3) · [Replicas](#def-13-3) · [Residual](#def-8-5) · [Retrieval](#def-9-6) · [Retrieval probe](#def-9-6) · [Revision](#def-4-4) · [RMS](#def-19-4) · [RMS and dBFS](#def-19-4) · [RTF and speed](#def-20-4) · [Running](#def-10-4) · [Runtime](#def-3-6)

**S**

[Sample parity](#def-18-6) · [Sample rate](#def-18-4) · [Sampling](#def-18-2) · [Sarvam](#def-15-7) · [Saturation](#def-23-4) · [Scalar read guard](#def-8-5) · [Scale granularity](#def-8-2) · [Scaling efficiency](#def-13-6) · [Sequence limit](#def-10-2) · [Sequence slots](#def-10-2) · [Served latency](#def-22-5) · [Service level objective](#def-5-5) · [Service time](#def-23-2) · [SHA](#def-4-4) · [Shared quantization](#def-8-4) · [ShareGPT](#def-6-7) · [Shuffle](#def-4-3) · [Sliding window](#def-6-5) · [SLO](#def-5-5) · [SNAC and Vocos](#def-18-3) · [Socratic tutor](#def-6-7) · [Speculative decoding](#def-9-7) · [Speedup and change](#def-5-7) · [Split gaps](#def-15-6) · [Stall](#def-19-5) · [Startup buffer](#def-20-3) · [Stream interval](#def-20-1) · [Stream rate](#def-14-4) · [Stream tok/s](#def-14-4) · [Streaming](#def-20-1) · [Student-day](#def-27-3) · [Substitution](#def-16-3) · [Summary](#def-9-5) · [Swap](#def-11-3) · [Sweep](#def-4-1)

**T**

[Tail latency](#def-5-2) · [Telemetry](#def-25-1) · [Temperature](#def-18-2) · [Tensor parallelism](#def-13-1) · [TF32](#def-18-6) · [Think time](#def-4-6) · [Throughput](#def-2-1) · [Throughput claim](#def-28-1) · [Throughput per stream](#def-14-4) · [Time per output token](#def-14-2) · [Timed window and drain](#def-14-6) · [Timeout](#def-26-5) · [Token and tokenizer](#def-6-3) · [Token budget](#def-10-3) · [Token ID](#def-6-3) · [Token-only estimate](#def-18-5) · [Tokenizer replacement](#def-15-4) · [Tokens/s](#def-14-4) · [Top-k](#def-18-2) · [Top-p](#def-18-2) · [Total rate](#def-2-1) · [Total tok/s](#def-2-1) · [TP](#def-13-1) · [TPOT](#def-14-2) · [Transcription](#def-22-1) · [Triton](#def-7-7) · [Truncation](#def-17-1) · [TSR](#def-24-3) · [TTFA](#def-19-1) · [TTFT](#def-14-1) · [TTS](#def-18-1) · [TTS generator](#def-18-1) · [Tutor capacity](#def-28-5) · [Two versus four GPUs](#def-28-5)

**U**

[Underrun](#def-19-5) · [Unseen pages](#def-17-6) · [Usable and live](#def-20-6) · [Usable audio](#def-20-6) · [Usable throughput](#def-2-6) · [Users](#def-2-4) · [utilization.compute](#def-25-3) · [utilization.copy](#def-25-4) · [utilization.gpu](#def-25-2) · [Utterance](#def-23-6)

**V**

[Valid](#def-5-4) · [Valid waveform](#def-21-1) · [vLLM](#def-3-6) · [Vocoder](#def-18-3) · [Voice Arena](#def-24-5) · [VRAM](#def-11-1)

**W**

[W4A16](#def-7-6) · [W4A16 and W8A8](#def-7-6) · [W4A8](#def-7-6) · [W8A8](#def-7-6) · [Waiting](#def-10-4) · [Warmup](#def-4-5) · [Watts](#def-25-6) · [Waveform](#def-18-3) · [Weights and activations](#def-7-1) · [WER](#def-16-1) · [Word error rate](#def-16-1) · [Worker](#def-17-3)

**X**

[Xe](#def-3-3) · [Xe reset](#def-26-1) · [XPU](#def-3-3) · [XPU dump](#def-25-1) · [xpu-smi](#def-25-1)

**Z**

[ZE_AFFINITY_MASK](#def-11-4)

<a id="topic-2"></a>

## 02 · Essentials · Read a benchmark result

Read each number with its unit, workload, hardware and test duration.
Start with the user’s wait, then check how many outputs were correct and on time.

<a id="def-2-1"></a>

### Throughput

Work completed per second of wall time.
A higher rate helps only if the result meets the quality and timing targets.

<a id="def-2-2"></a>

### Per-stream speed

How fast one response arrives once it has started.
On Adani, going from two to four tutor clients raised the total from 56.8 to 99.1 tok/s.
Median stream speed fell from 29.3 to 26.5 tok/s.

<a id="def-2-3"></a>

### Latency

Time from an event to a result for one request.
Name both endpoints.
Waiting for the first word and waiting for the answer to finish are different delays.

<a id="def-2-4"></a>

### Concurrency

Number of requests in flight at once.
A client can be waiting in a queue while another runs on a GPU.
A client is a source of work.

<a id="def-2-5"></a>

### Capacity

Highest tested load that met a stated set of rules for the stated duration.
A peak rate alone gives no guarantee about response time.

<a id="def-2-6"></a>

### Goodput

Useful work per second.
Count only outputs that meet the stated rules.
If all streams stall, live goodput is zero even when many audio files finish.

<a id="def-2-7"></a>

### Passes per minute

Count the turns that meet both timing limits and divide by measured minutes.
Trial 127 delivered 2,436 ÷ 15 = 162.4 passing turns per minute across all clients.

| Task | Count across the run | Check for one request |
| --- | --- | --- |
| LLM | Output tokens/s | First token and pace of text |
| OCR | Completed pages/s | Page time and text errors |
| TTS | Valid audio seconds produced/s | Audible start and playback gaps |
| ASR | Input audio seconds transcribed/s | Time to transcript and errors |

> In Intel trial 127, 21 clients shared 348.0 output tokens/s.
> The median stream ran at 18.2 tokens/s.
> Dividing 348.0 by 21 gives 16.6, which includes time outside active text delivery.

[Evidence](#evidence) · Reports A 2, C 2, I 2 and N 2–5

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-3"></a>

## 03 · Essentials · Hardware and software

The machine inventory tells you what was available.
The run configuration tells you which devices did the work.

<a id="def-3-1"></a>

### GPU

A graphics processing unit runs many calculations in parallel.
Its local memory holds model weights, working data and caches.

<a id="def-3-2"></a>

### CPU

The host processor prepares requests, coordinates GPU work and can decode audio.
Host RAM is separate from memory on each GPU.

<a id="def-3-3"></a>

### CUDA and XPU

CUDA is the NVIDIA compute platform.
In the Intel tests, XPU is the software device name for the Intel GPU.
Xe is the Linux driver that controls it.

<a id="def-3-4"></a>

### PCIe

The link between devices and the host.
A transfer across two CPU sockets can take a different path from a transfer between nearby cards.

<a id="def-3-5"></a>

### GB and GiB

A GB is one billion bytes.
A GiB is 1,073,741,824 bytes or 1,024 MiB.
Convert units before comparing a product label with a memory counter.

<a id="def-3-6"></a>

### Runtime

Software that runs inference.
PyTorch runs tensor operations.
Hugging Face Transformers loads model code. vLLM schedules generation.
Intel LLM Scaler is a separate distribution used in some runs.

<a id="def-3-7"></a>

### MIG

Multi-Instance GPU partitions a supported GPU into smaller devices.
The A100 tests used whole cards with this feature off.

| Host | Installed or tested hardware | Example allocation |
| --- | --- | --- |
| Adani | NVIDIA L40S · 48 GB | One GPU for Gemma |
| C-DAC cn14 | 3 × NVIDIA A100 · 40 GB each | Two GPUs for Pair A or B |
| Intel | 4 × Arc Pro B70 · 32 GB each | Four for Gemma, one for ASR |

> The Intel serving sweep ran one application at a time.
> Adding its LLM, OCR, TTS and ASR capacities would promise a combination the test never measured.

[Evidence](#evidence) · Reports A 2–6, C 4 and 14, I 16 and N 1

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-4"></a>

## 04 · Essentials · Load and repeatability

A comparison is easiest to interpret when the two runs differ in one setting.
A new model, language mix or queue policy can change the result.

<a id="def-4-1"></a>

### Benchmark and trial

A benchmark defines a task and measurement method.
A trial is one attempt.
A sweep repeats trials across settings or loads.
A pilot checks that the method works.

<a id="def-4-2"></a>

### Baseline and candidate

The reference configuration and the change under test.
Keep inputs, output limits, device count and software versions fixed when testing one change.

<a id="def-4-3"></a>

### Dataset and seed

A dataset is the input collection.
A seed controls a shuffle or sampling choice.
Reusing it helps match requests.
Replaying a clip increases exposure, without adding a new speaker.

<a id="def-4-4"></a>

### Revision

A version identifier for code, data or model files.
A commit hash names a version.
A digest helps check file identity.
Save these with the command and settings.

<a id="def-4-5"></a>

### Warmup

Initial work that loads weights, compiles operations or fills caches.
A cold start includes startup work.
A warm run measures a ready service.

<a id="def-4-6"></a>

### Burst and ramp

A burst sends requests together.
A ramp adds load over time.
A closed loop waits for a reply and any pause called think time.
An open loop follows a schedule even when the server slows.

<a id="def-4-7"></a>

### Paired repetitions

Run both configurations on matched work, vary order to reduce bias and compare within each pair.
This project needs at least six pairs for a finite two-sided 95% median interval.

| Intel ASR evidence | What it counts | What it tests |
| --- | --- | --- |
| 298 clips | Distinct recordings | Coverage of the sample |
| 5,364 requests | 18 passes over the set | Sustained service |
| 3 long runs | Different shuffle orders | Repeatability under load |

> A confidence interval describes uncertainty in an estimate across repetitions.
> A p95 describes the spread of requests within a run.
> Keep both separate from variation across datasets.

[Evidence](#evidence) · docs/guides/comparisons.md · Matched repetitions, bench/reporting/paired.py and N 1, 7

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-5"></a>

## 05 · Essentials · Percentiles and pass rules

Read a latency table from the middle to the slow end.
Check how many requests are absent before deciding that the service was fast.

<a id="def-5-1"></a>

### Mean and median

Mean is the sum divided by the count.
Median, or p50, is the middle after sorting.
For waits of 1, 1 and 10 seconds, the mean is 4 seconds and the median is 1.

<a id="def-5-2"></a>

### p95 and p99

About 95% or 99% of observations fall at or below these values.
Lower is better for delay.
The common helper interpolates.
The Intel gap chart uses the nearest rank.
A small trial gives little evidence about rare delays.

<a id="def-5-3"></a>

### p5

The fifth percentile highlights slow streams when the metric is speed.
A p5 of 1.36× means roughly 95% ran at least that fast.

<a id="def-5-4"></a>

### Denominator

The group counted in a rate.
Planned work can exceed issued work after a stop.
Completed work can include invalid output.
A blank cell means unavailable or inapplicable.

<a id="def-5-5"></a>

### SLO

A service level objective defines an acceptable outcome.
A passing timing result still needs separate quality and reliability checks.

<a id="def-5-6"></a>

### Joint pass

Count requests meeting both timing rules on the same turn.
Use issued turns for the timed tutor and planned requests for the full-context test.
Two separate 95% passes can cover different turns and leave only 90% passing both.

<a id="def-5-7"></a>

### Speedup and change

Divide new rate by old rate for speedup.
Subtract one and multiply by 100 for percent gain.
Subtract two percentages directly for percentage points.

| Project screen | Target | Direction |
| --- | --- | --- |
| LLM tutoring | First ≤3 s and token time ≤60 ms | ≥95% joint, <1% errors |
| OCR and ASR | p95 page ≤15 s or transcript ≤2 s | Lower is better |
| Live TTS | Onset ≤1.5 s, no stalls, speed ≥1.2× | All on one valid stream |

> 2,419 of 2,530 issued turns passed both Intel timing rules in trial 115.
> That is 95.6%.
> The remaining 111 missed at least one rule.
> This count alone cannot tell you which one.

[Evidence](#evidence) · config/spec.yaml, bench/core/metrics.py and N 1–2

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-6"></a>

## 06 · LLM · Models and token budgets

A large language model reads tokens and predicts the next one.
The number of tokens and how much text repeats drive much of the cost.

<a id="def-6-1"></a>

### LLM and inference

A large language model uses learned numbers called parameters to generate text.
Inference applies a trained model.
Gemma 4 31B has about 31 billion parameters.
IT indicates instruction tuning.

<a id="def-6-2"></a>

### Checkpoint

A saved version of a model.
Its configuration and tokenizer determine how inputs and outputs are represented.
A revision identifies which copy was tested.

<a id="def-6-3"></a>

### Token and tokenizer

A token can be part of a word, a whole word or punctuation.
A tokenizer maps text to numbered IDs and back.
Equal token counts can represent different amounts of text across languages.

<a id="def-6-4"></a>

### Context window

The token budget for the input and generated response together.
A limit of 4,096 with 128 reserved for the answer leaves at most 3,968 for input including formatting.

<a id="def-6-5"></a>

### Attention

The model weighs earlier tokens when processing a new one.
Layers repeat processing.
Heads look at different relationships.
A sliding window limits how far a local layer looks back.

<a id="def-6-6"></a>

### Generation limit

A maximum stops a long response.
A forced length holds work constant for a test.
EOS is the end-of-sequence signal that can stop natural generation earlier.

<a id="def-6-7"></a>

### Prompt

Input text and instructions given to the model.
ShareGPT provides sample chats.
The Socratic workload simulates a tutor with shared instructions and repeated turns.

| Gemma on C-DAC | Recorded value | Meaning |
| --- | --- | --- |
| Layers and width | 60 and 5,376 | Depth and feature count |
| Attention and KV heads | 32 and 16 | Attention paths and stored sets |
| Local window | 1,024 tokens | Local attention span |
| Profiles C and D | 16,384 tokens | Full request limit |

> Adani at 16 clients passed 395/400 short requests and 0/58 tutoring turns.
> Match the workload before comparing rates.

[Evidence](#evidence) · Reports A 2, C 3–4, I 2–3 and N 2, 7

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-7"></a>

## 07 · LLM · Precision and kernels

Smaller numbers can save memory.
A speed gain depends on which calculations use them and how the software converts them.

<a id="def-7-1"></a>

### Weights and activations

Weights are learned values reused for each request.
Activations are intermediate values computed from the current input.
The token cache has its own precision setting.

<a id="def-7-2"></a>

### FP32, FP16 and BF16

These floating-point formats trade range and precision for memory.
FP32 uses four bytes.
FP16 and BF16 use two.
BF16 keeps more range and fewer significant bits than FP16.

<a id="def-7-3"></a>

### INT4, INT8 and FP8

INT4 and INT8 store integer codes using four or eight bits.
FP8 stores eight-bit floating-point values.
Scaling data and temporary buffers also take memory.

<a id="def-7-4"></a>

### Quantization

Map values to fewer bits using a scale.
Dequantization converts them back for calculation.
The C-DAC checkpoint shared a symmetric scale within groups of 32 weights.

<a id="def-7-5"></a>

### QAT

Quantization-aware training exposes a model to rounding effects while it learns.
Adani used an existing QAT checkpoint.
Serving that model required no new training here.

<a id="def-7-6"></a>

### W4A16 and W8A8

W gives bits per weight and A gives bits per activation.
W4A16 means four and sixteen.
W8A8 means eight and eight.
W4A8 means four and eight.

<a id="def-7-7"></a>

### Kernel and fusion

A kernel is a device operation.
Marlin handled low-bit matrix work on A100.
Triton lets developers write GPU kernels.
Fusion combines steps to reduce repeated reads and writes.

| Intel experiment | Reference | Change | Observed rate |
| --- | --- | --- | --- |
| Qwen3-4B | Repeat conversion | Reuse INT8 inputs | 15.75 → 17.56 |
| Gemma · 4 prompts | FP16 inputs | INT8 inputs | 72.23 → 45.31 |

> Rates are output tokens/s within each test.
> Qwen removed 108 repeated conversions per forward pass.
> The Gemma test used INT8 cache and fixed 64-token answers.
> Switching activation precision slowed that case.
> These are separate experiments.

[Evidence](#evidence) · Reports A 2–3, C 4, I 2–4 and docs/hardware/intel-b70/gemma.md

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-8"></a>

## 08 · LLM · Precision controls in practice

A narrower format can store more history.
Each conversion between formats also takes time.
Separate the change to weights, inputs and cache when reading a test.

<a id="def-8-1"></a>

### KV precision

Using fewer bits for keys and values can free cache space.
On Adani with short inputs and a 4K limit, FP8 cache gave 101.0 total tokens/s against 113.7 for BF16 at 32 clients.

<a id="def-8-2"></a>

### Scale granularity

A scale relates a stored integer to its original value.
Per-token, per-head scaling gives each token and attention head a separate conversion factor.
It adds storage and processing.

<a id="def-8-3"></a>

### Accumulation

A matrix product sums many smaller products.
The Qwen INT8 reference added them in 32-bit integers before returning BF16 values.
This preserves more range for the sum.

<a id="def-8-4"></a>

### Input reuse

Several parts of an attention layer can use the same input.
Convert it once and share the result.
The Qwen test also shared an input between two operations in the feed-forward layer.

<a id="def-8-5"></a>

### Scalar read guard

A scalar is one number.
The Intel LLM Scaler patch skips two reads on the host when a layer returns no residual.
A residual carries earlier values forward.
The patch has no isolated speedup measurement.

<a id="def-8-6"></a>

### Greedy decoding

Choose the highest-scoring token each step.
A fixed output length and the same prompt help compare runtimes.
One matching response gives little evidence about general accuracy.

| One B70 · Qwen3-4B | Median total tok/s | What ran |
| --- | --- | --- |
| BF16 reference | 37.93 | Floating-point path |
| INT8 reference | 17.23 | Explicit conversions |
| INT8 follow-up | 36.17 | Fused operations and cache reuse |

> These short tests used one 20-token prompt and 16 output tokens.
> A separate two-card Intel test fit 16 full 32,768-token requests with FP8 KV, yet p95 first token took 3.07 hours.
> Fitting a request in memory says little about the wait.

[Evidence](#evidence) · Reports A 3 and I 3 · docs/hardware/intel-b70/gemma.md and layer-scalar.patch

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-9"></a>

## 09 · LLM · Cache and conversation history

Long prompts cost time to process and memory to keep.
Reusing the beginning of a prompt and shortening old history address different costs.

<a id="def-9-1"></a>

### Prefill

Process the input before returning the first token.
A long uncached prompt can delay other users.
Chunked prefill divides this work into smaller pieces so generation can continue between pieces.

<a id="def-9-2"></a>

### Decode

Generate output one step at a time using past context.
An LLM decode step predicts a token.
An OCR text decoder or TTS audio decoder converts a representation into another form.

<a id="def-9-3"></a>

### KV cache

The key and value cache saves attention data for earlier tokens.
A longer history leaves less room for other requests.
The cache can fill while other device memory remains reserved.

<a id="def-9-4"></a>

### Prefix caching

Reuse stored computation for the exact shared start of a prompt.
A difference near the beginning can prevent reuse later.
A hit saves prefill work.
It does not supply the answer.

<a id="def-9-5"></a>

### Compaction

Replace older dialogue with a shorter summary once history reaches a threshold.
This frees room for another turn.
Synthetic summaries test size and timing.
They cannot show if a tutor remembered a fact.

<a id="def-9-6"></a>

### RAG and retrieval

Retrieval-augmented generation adds selected source text to a prompt.
The separate long-context probe asks for a record placed near the start, middle or end.
Its score is separate from load timing.

<a id="def-9-7"></a>

### Speculative decoding

Propose several tokens and let the model verify them together.
On C-DAC, prompt lookup cut p95 time to first token by 0.46 s.
Median stream speed fell from 22.9 to 19.4 tokens/s.

| Tutor setting | Adani example | Intel trial 127 |
| --- | --- | --- |
| Context limit | 16,384 | 4,096 |
| Compaction threshold | 14,800 | 3,328 |
| Shared instructions | About 12,000 | 2,560 |
| New input / output | 1,000 / 1,000 | 192 / 128 |

> One C-DAC case reused about 12,032 of 13,889 input tokens.
> That leaves about 1,857 to process.
> Count cached tokens separately when estimating compute cost.
> C-DAC cut the summary from 1,500 to 800 tokens and the threshold from 32,000 to 14,800.
> Intel used a 256-token summary.

[Evidence](#evidence) · Reports A 2, C 3–5, I 3 and N 2, 7

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-10"></a>

## 10 · LLM · Scheduler and concurrency

Three limits work together.
The client offers work, the scheduler chooses what can run and the KV cache holds the active histories.

<a id="def-10-1"></a>

### Offered load

How many requests the test sends or keeps outstanding.
A client may wait before its request becomes active.
The peak active count is the highest observed count.

<a id="def-10-2"></a>

### Sequence limit

The vLLM option --max-num-seqs caps the sequences scheduled together.
Several launches here set 64 explicitly.
Check the command for each run.
The engine may admit fewer than 64 users.

<a id="def-10-3"></a>

### Token budget

The option --max-num-batched-tokens limits the tokens scheduled in one iteration across requests.
It controls how much work fits in a step.
It differs from the context limit per request.

<a id="def-10-4"></a>

### Continuous batching

When a sequence finishes, the engine can admit another while the rest continue.
Running and waiting counts show how much work is active and how much is queued.

<a id="def-10-5"></a>

### Preemption

The scheduler interrupts a request to make room for other work.
Restoring lost computation can add delay.
Full-context capacity in this harness requires zero preemptions.

<a id="def-10-6"></a>

### Full-context capacity

All planned users must overlap in generation, finish exact lengths and have healthy endpoint and device evidence.
Requests can complete one after another without meeting this rule.

| Sequence cap | Peak active | Peak KV used | Mean compute |
| --- | --- | --- | --- |
| 64 | 20 | 96.61% | 98.63% |
| 24 | 20 | 96.61% | 99.05% |
| 16 | 16 | 78.32% | 99.27% |

> Intel used 32 clients, 8,192 input tokens, four GPUs and 8 GiB of KV per GPU.
> Lowering the cap to 16 freed cache space while compute stayed near 99%.
> This limit cannot set a target GPU utilization.
> ASR used a separate batcher.

[Evidence](#evidence) · I 3–4, S and N 2 · 124–125

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-11"></a>

## 11 · LLM · Memory and host tuning

A larger cache lets more requests stay active.
Check the rate, user wait and host memory together before choosing a larger allocation.

<a id="def-11-1"></a>

### VRAM

The GPU’s local memory includes weights, reserved cache and working space.
Device memory used can stay high between requests.
KV occupancy measures the share of the cache in use.

<a id="def-11-2"></a>

### Memory budget

A fraction such as 0.92 sets a model executor memory budget.
An explicit KV allocation such as 8 GiB per card sets space for token history.
Neither is a compute target.

<a id="def-11-3"></a>

### Swap

When RAM is scarce the host can move memory pages to disk.
A rise in swap and low available RAM flag pressure.
They do not identify the cause of a reset.

<a id="def-11-4"></a>

### NUMA and affinity

Access to host memory can depend on the CPU socket.
Pinning keeps work on selected cores.
ZE_AFFINITY_MASK selects visible Intel devices.
Check device identity after remapping.

<a id="def-11-5"></a>

### CPU power policy

The host can favor performance over energy savings.
At 2,048 scheduler tokens, both tested policies gave 82.44 total tokens/s.
A 1,024-token run reached 84.29.

<a id="def-11-6"></a>

### Preallocation

Reserve a buffer before repeated work instead of allocating it each step.
This can reduce overhead at the cost of holding memory.
Test it separately before attributing a gain.

| KV per GPU | Peak active | Total tok/s | Min available RAM | Swap used |
| --- | --- | --- | --- | --- |
| 6 GiB | 15 | 84.29 | 43.06 GiB | — |
| 8 GiB | 20 | 85.87 | 43.15 GiB | 0.16 GiB |
| 10 GiB | 26 | 88.63 | 2.96 GiB | 0.32 GiB |
| 12 GiB | 31 | 89.37 | 0.23 GiB | 9.34 GiB |

> Four B70s, 64 clients.
> From 8 to 12 GiB the rate rose about 4.1% while available host RAM fell to 0.23 GiB.
> A dash means the value was unavailable.

[Evidence](#evidence) · Report I 3–4 and 6 · fixed 8,192 input and 256 output tokens

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-12"></a>

## 12 · LLM · Graphs and execution modes

A GPU can spend time waiting for the host to send the next operation.
Replaying a recorded sequence can reduce that overhead when shapes repeat.

<a id="def-12-1"></a>

### Eager execution

The runtime dispatches operations as the program reaches them.
This is a useful reference when testing a compiled or captured version.

<a id="def-12-2"></a>

### Compilation

The runtime prepares an optimized program for a device.
This can add startup cost.
Reusing compiled work can shorten later launches.

<a id="def-12-3"></a>

### Graph capture

Record operations for a shape and replay them with new data.
CUDA graphs did this on L40S.
Capture sizes describe shapes prepared for replay.
Other shapes may take another path.

<a id="def-12-4"></a>

### Capture sizes

The Intel short tutor profile specified 1, 2, 4 and 8.
This list does not prove which operations replayed during a 21-client load.

<a id="def-12-5"></a>

### Exact match

Two generated texts matched character for character.
A mismatch can still be correct.
Compare answer quality separately before accepting a speed improvement.

<a id="def-12-6"></a>

### Combined changes

A Qwen test with a fused INT8 path and preallocated cache reached 36.17 tokens/s.
Several settings changed together.
The result cannot isolate the benefit of fusion.

| Adani · 32 ShareGPT requests | Eager | Graph replay |
| --- | --- | --- |
| Total tok/s · run 1 | 104.1 | 233.1 |
| Total tok/s · run 2 | 102.5 | 241.7 |
| Mean total tok/s | 103.3 | 237.4 |
| Mean of run p95 response times | 69.66 s | 30.75 s |

> Each run produced 7,778 tokens.
> The rate rose 2.30×, or about 130%.
> The first graph launch took 90.63 s and the cached launch took 11.97 s.
> Only 15 of 32 texts matched the baseline exactly in each graph run.

[Evidence](#evidence) · Report A 3, N 2 and docs/hardware/intel-b70/gemma.md · INT8 trials

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-13"></a>

## 13 · LLM · Parallelism and scaling

Adding GPUs can spread computation and memory across devices.
Exchanging results and keeping every card busy also costs time.

<a id="def-13-1"></a>

### Tensor parallelism

Split a layer’s calculations across GPUs and combine the pieces.
TP4 means four participating ranks.
A rank is one participant in the distributed computation.

<a id="def-13-2"></a>

### Pipeline parallelism

Place successive groups of layers on different devices.
Each stage passes its output to the next.
A stage may wait when too little work reaches it.

<a id="def-13-3"></a>

### Replicas

Run independent model copies and route requests between them.
Each copy needs weights and cache.
This can reduce the space available to each request.

<a id="def-13-4"></a>

### All-reduce

A communication step combines partial results and gives the combined value to each rank.
A custom implementation uses a specialized communication path.

<a id="def-13-5"></a>

### Peer transfer

Move data directly between GPUs.
C-DAC Pair A crossed CPU sockets.
After a warmup stall, the retry disabled custom all-reduce and direct transfers together.
The cause remains uncertain.

<a id="def-13-6"></a>

### Scaling efficiency

Divide the rate increase factor by the resource increase factor.
Going from 386.2 to 564.7 tokens/s with twice the cards gives 1.46 ÷ 2, about 73% relative efficiency.

| Layout · 128 clients | Cards | Total tok/s | What changed |
| --- | --- | --- | --- |
| Intel TP2 | 2 | 386.2 | Reference run |
| Intel TP4 | 4 | 564.7 | One larger group |
| Intel two stages | 4 | 261.3 | Split layers |
| Intel two copies | 4 | 372.6 | Split traffic |

> C-DAC at 32 ShareGPT clients went from 625.3 to 788.4 total tok/s on one GPU and Pair A.
> An estimated 393/400 requests passed both limits on Pair A.
> At 64 clients Pair A reached 969.8, while p95 first token rose from 0.73 to 3.63 s.
> The faster total missed the first-token target.

[Evidence](#evidence) · Reports C 2–4 and I 2 · compare layouts within each test

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-14"></a>

## 14 · LLM · Timing a tutoring turn

Imagine a 128-token answer.
The first token arrives at 0.7 seconds and the response ends at 7.7 seconds.
The user spends 7 seconds reading the stream as it arrives.

<a id="def-14-1"></a>

### TTFT

Time to first token.
Start the clock when the client submits the request.
Queueing, prompt processing and transfer can all add to this wait.
The example takes 0.7 s.

<a id="def-14-2"></a>

### TPOT

Time per output token after the first.
For more than one token, divide the remaining time by the number of intervals.
Here 7,000 ms ÷ 127 = 55.1 ms per interval.

<a id="def-14-3"></a>

### ITL

Inter-token latency is the gap between individual tokens.
A p95 of turn-average TPOT can hide a long pause inside a turn.
Some clients estimate timings from reported intervals.

<a id="def-14-4"></a>

### Stream tok/s

The tutoring code divides all output tokens by time after the first token.
Here 128 ÷ 7 = 18.3 tokens/s.
The count differs by one from the interval count in TPOT.

<a id="def-14-5"></a>

### E2E

End-to-end time covers submission to completion.
The example takes 7.7 s.
Percentiles of separate stages can come from different turns.
Adding them cannot recover p95 E2E.

<a id="def-14-6"></a>

### Timed window and drain

Timed tutoring credits the share of decode within the window.
Turns started inside it can finish later during drain and still count for pass rates.
A burst can include the whole drain.

| Intel · 900 s each | 21 clients | 23 clients |
| --- | --- | --- |
| Total / median stream tok/s | 348.0 / 18.2 | 361.3 / 17.2 |
| p95 TTFT / TPOT | 0.704 s / 57.68 ms | 0.711 s / 59.77 ms |
| p95 E2E | 7.74 s | 8.17 s |
| Both rules met | 2,436 / 2,436 | 2,419 / 2,530 |

> The four-card short tutor passed at 23 clients, with more margin at 21.
> At 24 clients a cap of 20 gave a 5.09 s first-token p95.
> A cap of 23 gave 61.73 ms TPOT at p95.
> Different rules failed.

[Evidence](#evidence) · bench/workloads/llm/sessions.py, C 2–3 and N 2 · 115, 124, 125, 127

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-15"></a>

## 15 · OCR · From a page to words

Optical character recognition turns a page image into text.
First find the text, then read the pieces, convert IDs to characters and arrange them in order.

<a id="def-15-1"></a>

### Layout detection

Find rectangles containing text.
A missed paragraph never reaches the reader.
A box around two columns can mix their words.

<a id="def-15-2"></a>

### Crop and block

A crop is the image inside a rectangle.
Isolated blocks give the recognizer a prepared input.
A full page also tests box detection and ordering.

<a id="def-15-3"></a>

### Recognizer

The part of IndicOCR that predicts a sequence of token IDs from an image.
Giving it reference boxes helps separate text recognition from layout mistakes.

<a id="def-15-4"></a>

### Checkpoint decoder

Use the text conversion rules supplied with the trained model.
The old processor joined some words and produced damaged characters.
Applying the matching rules restored spaces from the same stored IDs.

<a id="def-15-5"></a>

### Reading order

The order in which boxes become page text.
Correct words can score poorly if columns, headings or lines are joined in the wrong order.

<a id="def-15-6"></a>

### Gap splitting

Separate regions at large blank spaces before reading them.
On the tested unseen pages this added no benefit at a 512-token limit.
A layout change needs its own comparison.

<a id="def-15-7"></a>

### Document sets

Sarvam provides isolated blocks.
Nayana Natural provides Hindi and Kannada pages.
The separate Bodhan page test scored 166 printed pages at 44.16% WER and 33 handwritten pages at 26.48%.
These samples differ in language and content.

| Same generated IDs | Sample | Processor | Checkpoint |
| --- | --- | --- | --- |
| Hindi block WER | 51 blocks | 99.46% | 7.55% |
| Kannada block WER | 51 blocks | 99.49% | 16.70% |
| Adani region CER | 20 pages | 54.42% | 47.51% |

> Imagine that the IDs represent “red”, a space and “book”.
> One conversion prints “redbook”.
> The matching conversion prints “red book”.
> This illustration explains the change without retraining.
> The 7.55% result applies only to isolated Hindi blocks.

[Evidence](#evidence) · Reports A 4 and I 7–9 · IndicOCR on Sarvam blocks and Nayana pages

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-16"></a>

## 16 · OCR · Text errors and coverage

OCR and speech recognition both compare a prediction with a reference.
Read the scoring unit and which missing text the scorer includes.

<a id="def-16-1"></a>

### WER

Word error rate is the number of word edits divided by reference words.
Lower is better.
Three edits against 20 reference words give 15%.

<a id="def-16-2"></a>

### CER

Character error rate applies the same idea to characters.
A single spelling error can count as an entire word error.
Whitespace and Unicode handling matter.

<a id="def-16-3"></a>

### Edit distance

The fewest substitutions, deletions and insertions needed to turn one sequence into the other.
Extra words are insertions.
Missing words are deletions.

<a id="def-16-4"></a>

### Normalization

Apply the same agreed text rules before scoring.
The multilingual speech test standardized case, punctuation, Unicode and spacing.
Its character score retained spaces.

<a id="def-16-5"></a>

### Region matching

Pair detected and reference boxes by overlap.
Missing reference text can count as deletions.
Report matched boxes alongside error on the whole set.

<a id="def-16-6"></a>

### Page versus region

Page scoring compares joined text in reading order.
Region scoring compares boxes.
A matched-only score leaves out missed areas.
A full region score can include them.

<a id="def-16-7"></a>

### IoU

Intersection over union divides the area shared by two boxes by the area covered by either.
The region scorer pairs boxes one to one, taking the highest overlaps first.
It requires IoU of at least 0.5.

| Illustration | Words in reference | Word edits | WER |
| --- | --- | --- | --- |
| Reference “read this book” | 3 | 0 | 0% |
| Prediction “read book” | 3 | 1 deletion | 33.3% |
| Prediction “read that page” | 3 | 2 substitutions | 66.7% |
| Four extra words | 3 | 4 insertions | 133.3% |

> Error can exceed 100% because predictions can add unlimited text.
> On the Intel Nayana sample, 75 of 143 regions matched.
> A recognizer score on those matches alone would hide the other 68.

[Evidence](#evidence) · Reports A 4, I 7–9 and 15, N 3 and bench/workloads/ocr/run.py

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-17"></a>

## 17 · OCR · Page speed and output limits

A short output limit can stop repeated text quickly.
It can also cut off a long paragraph.
Compare caps within each set.
C-DAC used English OmniDocBench pages.
Intel used ten Hindi and ten Kannada Nayana pages.

<a id="def-17-1"></a>

### Output cap

The maximum number of new tokens per crop.
Increasing it can rescue cut-off lines or give repeated text more room.
Score the entire page at each limit.

<a id="def-17-2"></a>

### Crop batch

How many regions the recognizer processes together.
Eight crops per batch can all belong to one page.
The number is independent of the page count.

<a id="def-17-3"></a>

### Worker

A process that accepts work.
Two workers can process separate pages at once but each consumes memory.
Check how many model copies fit.

<a id="def-17-4"></a>

### FLA

Flash Linear Attention uses an optimized attention operation.
Adani with two workers rose from 0.312 to 0.340 total pages/s at unchanged 47.51% region CER.
One worker fell from 0.171 to 0.138.

<a id="def-17-5"></a>

### Pages/s

Completed pages divided by wall time.
This includes overlapping workers.
The p95 page delay instead follows individual pages.
Page size and language affect both.

<a id="def-17-6"></a>

### Held-out pages

Images reserved for evaluation.
Intel unseen Hindi page WER fell from 59.83% to 49.67% as the cap rose from 128 to 512 tokens.
Kannada fell from 58.98% to 42.83%.

| 20 pages per set | Cap per crop | p95 page | Region CER |
| --- | --- | --- | --- |
| C-DAC English | 2,048 | 34.17 s | 124.69% |
| C-DAC English | 128 | 7.58 s | 49.10% |
| Intel Nayana · GPU 0 | 128 | 6.15 s | 47.48% |
| Intel Nayana · GPU 0 | 256 | 9.34 s | 39.40% |

> On Intel the longer cap improved CER by 8.08 percentage points and cost 3.19 s at p95.
> A separate BF16 test on GPU 2 reached about 0.19 pages/s.
> Both 100-page trials reset.
> Short-page timing cannot establish sustained capacity.

[Evidence](#evidence) · Reports A 4, C 6–7, I 8 and N 3 · 018, 022, 076, 096, 107, 117, 126, 128

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-18"></a>

## 18 · TTS · Speech tokens and sound

Text to speech converts written words to sound.
Indic-Speak predicts audio codes.
A decoder turns codes into samples that a player can send to a speaker.

<a id="def-18-1"></a>

### TTS generator

The model reads the prompt and emits speech tokens.
Tests used six Hindi, five English and one Kannada prompt.
The 2,520-token cap can cut off long answers.

<a id="def-18-2"></a>

### Sampling

Temperature controls how strongly generation favors likely choices.
Top-k keeps the k most likely choices.
Top-p keeps choices up to a cumulative probability.
Tests used 0.6, 50 and 0.9 respectively.

<a id="def-18-3"></a>

### SNAC and Vocos

SNAC represents sound with compact codes.
Vocos helps turn the decoded features into a waveform.
A waveform is the sequence of sound samples over time.

<a id="def-18-4"></a>

### Sample rate

24 kHz means 24,000 samples per second.
Here seven audio tokens represent one 2,048-sample frame.
That is about 85.3 ms, or 82.03 tokens per audio second.

<a id="def-18-5"></a>

### Token-only estimate

Divide generated audio tokens by 82.03 to estimate seconds of sound.
The C-DAC test at 16 clients estimated 22.11 audio s/s total, p5 1.36× per stream.
It skipped sound conversion.

<a id="def-18-6"></a>

### PCM16 and TF32

PCM16 stores each sound sample as a 16-bit integer.
C-DAC checked streamed samples against full decoding within one PCM16 step.
The FP32 decoder disabled TF32, a reduced-precision path for matrix math.

<a id="def-18-7"></a>

### Decoder placement

Move sound conversion from CPU to GPU, change thread count or use a separate GPU.
Intel replay held input fixed so the comparison excluded generation.

| Same 154 calls | CPU · 1 thread | CPU · 4 threads | GPU 3 |
| --- | --- | --- | --- |
| Total decode time | 55.92–57.01 s | 15.38–15.70 s | 0.90–1.97 s |

> A GPU made sound conversion much faster in the replay.
> A listener still depends on when new tokens arrive.
> In the Intel streaming tests, GPU 2 ran the BF16 generator and GPU 1 ran the FP32 decoder.

[Evidence](#evidence) · Reports A 5, C 8–9, I 12 and N 4 · bench/workloads/tts/waveform.py

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-19"></a>

## 19 · TTS · When a listener hears speech

One measured response contained 4.608 seconds of audio.
Follow its clock from the request to the last sound.
The player waited for a 250 ms buffer.

<a id="def-19-1"></a>

### First chunk

The first decoded samples reached the client at 1.031 s.
These samples may start with silence.
Adani measured this event.
At two clients, BF16 produced 1.11 audio s/s in total with p95 first chunk at 1.89 s.
All 12 streams stalled.

<a id="def-19-2"></a>

### Playback start

The buffer held enough audio to start the simulated player at 1.225 s.
The player fills in chunks.
A 250 ms target does not add exactly 250 ms to first arrival.

<a id="def-19-3"></a>

### Audible onset

Sound first reached the detection threshold at 1.305 s.
The first 80 ms of playback were quiet.
This estimate excludes a real device’s speaker delay.

<a id="def-19-4"></a>

### RMS and dBFS

Root mean square measures signal level over a short frame.
Decibels relative to full scale express that level.
Here the first 20 ms frame at or above −40 dBFS marks sound.

<a id="def-19-5"></a>

### Stall

The player runs out of samples before the next chunk arrives.
Fifteen interruptions added 0.397 s of waiting.
Silence encoded in the recording is different from a supply gap.

<a id="def-19-6"></a>

### Completion

The server finished delivery at 5.385 s.
The simulated player finished around 6.23 s because audio still in the buffer had to play.

| Event | Elapsed | What the user gets |
| --- | --- | --- |
| First chunk | 1.031 s | Samples reach client |
| Playback starts | 1.225 s | Quiet opening |
| First sound | 1.305 s | Within the 1.5 s limit |
| Playback ends | 6.230 s | 15 interruptions |

> Playback end ≈ 1.225 s start + 4.608 s of audio + 0.397 s of gaps.
> The start was fast enough.
> The gaps failed the live rule.

[Evidence](#evidence) · A 5 and N 4 and 7 · trial 067, Hindi prompt seed 1000 · simulated playback

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-20"></a>

## 20 · TTS · Streaming controls and speed

A stream releases audio in parts.
Buffered mode waits for the complete recording.
Measure both the initial wait and the ability to keep playing.

<a id="def-20-1"></a>

### Stream interval

How often the generator releases token updates.
The Intel profile used seven tokens.
This controls delivery to the decoder.
A user may need several updates before hearing sound.

<a id="def-20-2"></a>

### Flush and lookahead

Flush releases decoded audio in groups.
Lookahead keeps future frames available for context at a boundary.
Intel used two frames per flush and eight of lookahead.

<a id="def-20-3"></a>

### Startup buffer

Audio saved before playback begins.
More can cover an uneven supply at the cost of a later start.
C-DAC with eight-frame flush and 0.50 s buffer gave 12/12 usable then 10/12 at four clients.

<a id="def-20-4"></a>

### RTF and speed

Real-time factor equals elapsed seconds divided by audio seconds.
Below 1 is faster than real time.
Speed is its inverse.
Trial 067 took 5.385 s for 4.608 s of sound, or 1.17 RTF and 0.86× speed.

<a id="def-20-5"></a>

### After-start speed

Divide remaining audio after the first chunk by the remaining delivery time.
A fast average can still hide gaps.
The Intel single-client median was 0.97×.

<a id="def-20-6"></a>

### Usable and live

Usable means valid, audible within 1.5 s and free of stalls.
The live check also requires 1.2× speed per stream after start, using whole-clip speed when necessary.

| Intel · 3 trials per row | Valid | p95 onset | Stalled | Live |
| --- | --- | --- | --- | --- |
| Stream · 1 client | 36/36 | 1.33–1.34 s | 36 | 0 |
| Stream · 8 clients | 31/36 | 1.44–1.46 s | 31 | 0 |
| Buffered · 8 clients | 34/36 | 9.55–9.77 s | 0 | 0 |

> Across the entire sweep, 320 of 367 streaming attempts were valid and all 320 stalled.
> At eight clients, lowering the sequence cap from 8 to 4 raised p95 onset from 1.45 to 12.28 s.
> Neither cap fixed the stalls.

[Evidence](#evidence) · Reports A 5, C 8–9, I 10–11 and N 4 · 067, 098, 105, 121, 122

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-21"></a>

## 21 · TTS · Speech quality and validity

A valid audio file can arrive late, sound unnatural or say the wrong word.
Keep file checks, timing, intelligibility and listening judgments separate.

<a id="def-21-1"></a>

### Valid waveform

The request completed and passed audio checks such as the expected finish and agreement between streamed and full decoding.
Count invalid attempts in the denominator for reliability.

<a id="def-21-2"></a>

### Length failure

Generation reached the output cap.
In one Intel sample two English prompts accounted for all 27 failures.
Averaging only finished prompts hides this selection effect.

<a id="def-21-3"></a>

### Intelligibility

How well a listener can recover the words.
An independent ASR model transcribes generated speech and the scorer compares it with the original text.
Errors can come from either model.

<a id="def-21-4"></a>

### Calibration

Run the recognizer on human recordings with reference transcripts.
This estimates how often the judge makes mistakes even when the speech is real.

<a id="def-21-5"></a>

### Listening comparison

Randomize which recording plays first and conceal the settings.
Listeners can choose a preference or tie.
Naturalness, speaker identity and rhythm need checks apart from WER.

<a id="def-21-6"></a>

### Coverage

Count distinct prompts by language and use case.
Repeating one Kannada prompt 16 times tests consistency on that sentence.
It says little about general Kannada quality.

| Intel · earlier sample | Valid / issued | Word edits / words | WER |
| --- | --- | --- | --- |
| Hindi | 96/96 | 98 / 1,344 | 7.29% |
| English | 53/80 | 98 / 907 | 10.80% |
| Kannada | 16/16 | 16 / 80 | 20.00% |
| All | 165/192 | 212 / 2,331 | 9.09% |

> The follow-up scored a different set of 101 valid clips.
> WER was 7.9% for one stream, 7.4% for eight streams and 8.5% for eight buffered clients.
> The small difference alone cannot establish a preferred voice.

[Evidence](#evidence) · Reports A 5, I 11, N 4 and docs/workloads/tts.md

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-22"></a>

## 22 · ASR · Speech recognition and batching

Automatic speech recognition converts speech into text.
One server can process several recordings in a single call.
The fastest setting depends on how requests arrive.

<a id="def-22-1"></a>

### ASR service

Indic-Transcribe-Core received an uploaded recording and its language.
The Intel service ran a PyTorch worker.
Its batch controls apply here.
The vLLM sequence cap has no effect on this service.

<a id="def-22-2"></a>

### Audio s/s

Total seconds of input speech transcribed per elapsed second.
An aggregate 176.4 audio s/s means 176.4 seconds of recordings processed each second across the test.

<a id="def-22-3"></a>

### Batch size

Maximum clips grouped into one model call.
A batch can be smaller than the cap.
Adani with two clients improved total audio throughput by 56% when the cap doubled.

<a id="def-22-4"></a>

### Batch wait

Maximum time to let nearby requests join a group.
A full batch can start immediately.
Long waits can harm a lightly loaded service.

<a id="def-22-5"></a>

### Served latency

The client times upload, queue, model work and response.
Loopback HTTP means client and server used the same host.
A remote user also depends on the network.

<a id="def-22-6"></a>

### Deadline and late count

A transcript can be correct and still miss the two-second target.
A passing p95 allows some late requests.
Record their count and any missing responses.

<a id="def-22-7"></a>

### Manifest

The file listing the audio, language and reference text for each input.
C-DAC selected 137 ReadNet and 63 FLEURS clips.
The second 16-client run had 562 word edits in 4,488 reference words, or 12.52% WER.

| Run · 200 clips | Clients | Batch | Total audio s/s | p95 total |
| --- | --- | --- | --- | --- |
| Adani FP32 | 2 | 1 | 15.70 | 3.18 s |
| Adani FP32 | 2 | 2 | 24.43 | 1.96 s |
| Adani repeat | 2 | 2 | 25.09 | 2.04 s |
| C-DAC BF16 | 16 | 8 | 176.4 | 1.58 s |

> Adani WER held at 14.81% in the paired comparison.
> The repeat crossed the timing limit.
> At 20 C-DAC clients with a batch cap of 20, a 5 ms wait gave 116/200 on time.
> An 80 ms wait gave 200/200.

[Evidence](#evidence) · Reports A 6, C 10–11, I 13 and N 5 · bench/workloads/asr/served.py

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-23"></a>

## 23 · ASR · Why a longer wait helped

On Intel, 20 clients sent 894 requests in the same order in each test.
One FP16 worker on GPU 3 accepted up to 20 clips.
Only the batch wait changed.

<a id="def-23-1"></a>

### Queue time

Time a request spends waiting for the worker.
If the worker starts with 14 clips, the next six can wait through a whole call even when they arrive a moment later.

<a id="def-23-2"></a>

### Service time

Time for the worker to process a group.
A larger group can take longer per call and still return more transcripts per second.

<a id="def-23-3"></a>

### Batch formation

With 10 ms the worker split arrivals into groups such as 14 and 6.
With 40 ms it formed groups of 20 until the last 14.
Most requests avoided an extra round of work.

<a id="def-23-4"></a>

### Saturation

More offered work raises the queue or delay faster than useful throughput.
At 21 clients only three of five tests with a 24-clip cap passed.
At 20 clients with cap 20, all eight passed.

<a id="def-23-5"></a>

### Repeatability

A setting that passed once can fail after a restart or a longer run.
The eight passing tests returned 20,562 transcripts.
Three longer tests repeated 298 clips in different orders.

<a id="def-23-6"></a>

### Offline replay

A direct model run skips HTTP serving.
C-DAC measured 50.67 audio s/s on 406 joined utterances.
It scored latency and accuracy on only 30.
Compare this separately from concurrent uploads.

| Same request order | 10 ms wait | 40 ms wait |
| --- | --- | --- |
| p95 queue | 1.630 s | 0.003 s |
| p95 service | 1.74 s | 1.91 s |
| p95 client total | 3.23 s | 1.93 s |
| Late / issued | 722 / 894 | 20 / 894 |
| Total audio s/s | 122.0 | 198.8 |
| WER | 13.93% | 13.93% |

> Each longer test used 5,364 requests.
> Total throughput was 207.3–210.2 audio s/s, p95 response time was 1.86–1.89 s and WER was about 13.95%.
> This result applies to Hindi, Marathi and Kannada audio with supplied language labels.

[Evidence](#evidence) · C 10–11, N 5 and 7 · matched trials 119 and 089, long trials 116, 129, 135

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-24"></a>

## 24 · ASR · Word errors and task success

A transcript can miss a single number and make the task fail.
Count the values that matter to the user as well as the total word errors.

<a id="def-24-1"></a>

### Entity

A marked value such as a name, date or amount.
Reference annotations specify the text and accepted alternatives.
An alias allows another spelling of the same value.

<a id="def-24-2"></a>

### Entity accuracy

Correct mentions divided by reference mentions across completed requests with marked values.
Three of four values correct gives 75% even if the user needed all four.

<a id="def-24-3"></a>

### TSR

Task success rate.
Clip TSR requires every marked value in a completed clip to match.
On-time TSR also requires the deadline and counts all offered clips with entities, including errors.

<a id="def-24-4"></a>

### Pooled WER

Add edits across clips and divide by all reference words.
A long transcript weighs more than a short one.
A simple average of language percentages answers another question.

<a id="def-24-5"></a>

### OI-WER

The OI-WER scoring method permits listed spelling or writing alternatives.
The Voice Arena Hindi scorer uses a network of accepted reference paths.
Keep this score separate from single-reference WER.

<a id="def-24-6"></a>

### Language mix

Different languages and recording sources contribute different numbers of words.
The Bodhan quality set covers 500 clips with 23 language codes.
The three-language timing workload has narrower coverage.

| Intel speech set | Word edits | Words | WER |
| --- | --- | --- | --- |
| Svarah | 477 | 4,574 | 10.43% |
| DiarBench | 4,828 | 27,930 | 17.29% |
| MUCS | 1,194 | 3,410 | 35.01% |
| All five sources | 8,526 | 51,102 | 16.68% |

> MUCS had the highest error rate.
> The pooled row also includes Lahaja and FLEURS.
> DiarBench contributed the most errors because it contained more words.
> On Adani, batching raised on-time Hindi task success from 23/41 to 30/41 even with unchanged overall WER.

[Evidence](#evidence) · Reports A 6, C 10–12 and I 15 · docs/workloads/asr.md

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-25"></a>

## 25 · Diagnostics · GPU activity and memory traffic

A device counter reports activity over a sampling interval.
Compare it with completed requests, errors and driver events on the same clock.

<a id="def-25-1"></a>

### Telemetry

Measurements collected while a workload runs.
The Intel sampler used xpu-smi dump once per second on all cards.
The service exported separate queue and cache counters at /metrics.

<a id="def-25-2"></a>

### GPU busy

The Intel utilization.gpu field tracks the busiest engine’s active time in the sample.
A near-100% reading can occur while few useful results reach the client.

<a id="def-25-3"></a>

### Compute

The utilization.compute field records activity on compute engines.
It cannot tell us how many arithmetic operations were useful or what fraction of peak speed the model reached.

<a id="def-25-4"></a>

### Copy engine

The utilization.copy counter tracks data transfer activity.
Copy and compute can overlap.
Adding their percentages can double count time.

<a id="def-25-5"></a>

### Memory bandwidth

The rate of data moving through memory.
The bandwidth percentage reports traffic relative to capacity.
Memory used measures storage occupied, in units such as MiB.

<a id="def-25-6"></a>

### Power

Watts measure energy per second.
Multiply average watts by seconds to get joules over that interval.
Use the same devices and time window for an energy comparison.

| ASR · GPU 1 | Samples | Busy | Compute | Bandwidth | Power |
| --- | --- | --- | --- | --- | --- |
| Before reset | 100 | 91.80% | 91.80% | 10.75% | 115.2 W |
| After reset | 59 | 99.96% | 1.17% | 0.10% | 99.2 W |

The Intel sampler recorded the counters with this command.

~~~bash
xpu-smi dump --device=-1 --metrics ALL --interval 1 --date --format=csv,nounits
~~~

> These are means over one-second samples.
> Busy stayed near 100% after the reset while compute fell to 1.17%.
> Only 164 of 200 transcripts came back.
> A high busy reading alone cannot explain a reset or prove progress.

[Evidence](#evidence) · Report I 14 and 16 · intel-telemetry.csv, reset series

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-26"></a>

## 26 · Diagnostics · Resets and failure evidence

When work stops, identify the affected physical device, align the logs by time and check what users received.
Keep failed trials visible.

<a id="def-26-1"></a>

### Engine reset

The Xe driver resets an execution engine after a fault or timeout.
In-flight work can stop.
A reset log records the event.
It rarely establishes the underlying cause by itself.

<a id="def-26-2"></a>

### Device dump

A snapshot of driver and device state saved for diagnosis.
Match the PCI address and the time recorded inside the dump to the event.
A new copy of an old snapshot is stale evidence.

<a id="def-26-3"></a>

### Journal and UTC

The Linux kernel journal records driver events.
UTC is the common time reference.
Match journalctl -k timestamps to sensor samples.
A PCI address identifies the physical GPU on this host.

<a id="def-26-4"></a>

### OOM

Out of memory.
A failed allocation on the device and a host operating system killing a process for lack of RAM require different evidence.
A driver reset alone proves neither.

<a id="def-26-5"></a>

### HTTP 429 and timeout

429 means the service rejected a request as too many requests.
A timeout means no response arrived before the limit.
The earlier ASR incident had 34 rejections and two timeouts.

<a id="def-26-6"></a>

### Co-load

Run two applications at the same time.
Intel GPU 1 ASR p95 was 1.883 s alone and 2.006 s alongside OCR.
This observation needs repeats to isolate interference.

| Intel serving sweep | Xe resets | Interpretation |
| --- | --- | --- |
| OCR | 10 | Includes two interrupted long trials |
| LLM | 2 | Exclude interrupted capacity trials |
| ASR and TTS | 0 | Earlier runs did record resets |
| All workloads | 12 | 8 matched dumps, 4 without a match |

> Only five events had a recent sample.
> All five showed 99.99% compute.
> ASR trial 116 averaged 98.37% compute and finished.
> Eight earlier TTS incidents showed just one or two active sequences.
> No test established that lowering the cap prevents resets.

[Evidence](#evidence) · Report I 16–17, N 6 and xe-events.csv · separate test periods

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-27"></a>

## 27 · Planning · From capacity to cost

Cost depends on useful work per GPU and how much of the paid day serves customers.
The examples below explain the arithmetic without quoting a rental price.

<a id="def-27-1"></a>

### GPU-second

One allocated GPU for one second.
Four GPUs for 10 seconds consume 40 GPU-seconds.
Divide GPU count by aggregate units per second for GPU-seconds per unit.

<a id="def-27-2"></a>

### GPU-hour

3,600 GPU-seconds.
Multiply GPU-hours by the price per GPU-hour for compute cost.
Check whether the quote covers a single device or a whole server.

<a id="def-27-3"></a>

### Student-day

The assumed workload of one student in one day.
The planning file uses 10 minutes each of ASR and TTS, 10 pages, 2 million cached input tokens and 100,000 each of new input and output tokens.

<a id="def-27-4"></a>

### Billable utilization

Share of paid time spent on billable work.
The planning assumption is 30%.
Divide pure compute cost by 0.30 to include idle time.
This is a business assumption independent of GPU busy.

<a id="def-27-5"></a>

### Hosted API

An external service can bill for cached tokens, new input, generated tokens, audio minutes or pages.
Match units and verify prices before comparing to self-hosting.

<a id="def-27-6"></a>

### Cost per month

Multiply GPU-seconds per student-day by days and the hourly rate, then divide by 3,600 and billable utilization.
The planning file assumes 30 days.
Include other infrastructure separately.

| Illustration using trial 127 | Calculation | Result |
| --- | --- | --- |
| GPU-s per output token | 4 ÷ 348.0 | 0.01149 |
| 100,000 output tokens | 400,000 ÷ 348.0 | 1,149 GPU-s |
| Compute hours per month | 1,149 × 30 ÷ 3,600 | 9.58 GPU-h |
| Paid hours at 30% | 9.58 ÷ 0.30 | About 31.9 GPU-h |

> This example assumes the same prompt mix and sustained rate as the 21-client short tutor.
> It covers only the LLM line.
> A different cache hit rate, longer prompts or a stricter quality rule can change the estimate.

[Evidence](#evidence) · config/spec.yaml and bench/reporting/cost.py · planning assumptions

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="topic-28"></a>

## 28 · Planning · Which result should I quote?

State the workload, devices, offered load, time window or sample size, total rate, per-request outcome and limits.
Compare only runs that share the same test conditions.

<a id="def-28-1"></a>

### Throughput claim

Intel TP4 reached 697.7 total output tokens/s at 512 ShareGPT clients.
The p95 first token took 132.69 s and 26 responses were empty or whitespace.
This is a burst result.

<a id="def-28-2"></a>

### Interactive claim

Intel trial 127 used four B70s for 15 minutes with 21 short-history tutoring clients.
All 2,436 turns met both timing rules.
The test measured delivery speed.
It did not grade teaching quality.

<a id="def-28-3"></a>

### Quality claim

Using the matching decoder reduced Hindi WER from 99.46% to 7.55% on 51 isolated blocks.
Keep the block count in the sentence.
Full-page results include layout errors.

<a id="def-28-4"></a>

### Reliability claim

Intel ASR passed eight of eight tests at 20 clients with the selected settings.
That evidence covers the tested clips and duration.
A production uptime estimate would need a different study.

<a id="def-28-5"></a>

### Two versus four GPUs

The earlier 60 s Intel tutor passed at two clients on two B70s with BF16 and eager execution.
Trial 127 used four cards, FP16, 4 GiB of KV per card and graph capture settings.
The gain to 21 clients reflects a different setup.
These tests cannot isolate the effect of one change.

<a id="def-28-6"></a>

### Profile

A named group of settings that can be run together.
The B70 serving profiles preserve selected settings for reproduction.
An experimental profile can still fail a quality or playback check.

| Intel profile | Setting worth retaining | Limit on the claim |
| --- | --- | --- |
| LLM | TP4 · 32 slots · 512 tokens/step | Short tutor context |
| OCR | 256 tokens · 8 crops · 1 worker | Long trials reset |
| TTS | Separate generator and decoder | No live pass |
| ASR | 20 clips · 40 ms wait · FP16 | Known language, local client |

> Use the evidence key to trace each example.
> At 24 clients, two C-DAC GPUs passed 688/688 short tutoring turns.
> They also passed 45/45 long turns at five clients.
> Even within one site, changing GPU count and load together makes the cause of a change hard to isolate.

[Evidence](#evidence) · Reports A 2–6, C 2–14, I 2–17 and N 1–7 · evidence through 16 December 2026

[Topics](#benchmark-glossary) · [A–Z index](#lookup)

<a id="evidence"></a>

## Evidence key

Letters identify reports and numbers identify pages.
The two Intel follow-up archives are local evidence under results/intel-benchmark/.

### A · [Adani L40S](../reports/adani-l40s/adani-l40s.pdf)

Pages 2–6 cover Gemma, OCR, speech synthesis and transcription.
The graph comparison uses two runs per mode.

### C · [C-DAC Airawat A100](../reports/cdac-a100/cdac-a100.pdf)

Pages 2–5 cover Gemma, 6–7 OCR, 8–9 TTS and 10–12 ASR.
Pages 13–14 cover the node.
See cdac-tuning.csv and cdac-runs.csv.

### I · [Intel Arc Pro B70](../reports/intel-b70/intel-b70.pdf)

Pages 2–6 cover model serving, 7–15 cover OCR and speech, and 16–17 cover resets.
See intel-runs.csv and intel-telemetry.csv.

### N · Intel serving tests

The 16 December follow-up contains 140 trials.
Trial numbers refer to trial-results.csv in the local archive b70-night-20261215-yySiRK.
The report is intel-b70-serving-capacity.pdf.

### S · Sequence cap test

The local archive b70-seq-limit-BkQoeGeu contains sequence-results.csv.
Filter for 8,192 input tokens to reproduce the table on page 10.

### P · [Reproducible settings](../hardware/intel-b70/README.md)

The optional profiles in docs/hardware/intel-b70/README.md support larger ASR batches.
The standard defaults stay unchanged.

### M · [Metric definitions](../../config/spec.yaml)

See config/spec.yaml for thresholds and assumptions.
The bench directory contains the scoring and timing implementations.

### V · [Engine settings](https://docs.vllm.ai/en/stable/configuration/engine_args/)

The vLLM engine argument reference explains sequence limits, token budgets and cache controls.
The launch command establishes the setting used in a test.

### Measurement code

- [bench/workloads/llm/sessions.py](../../bench/workloads/llm/sessions.py)
- [bench/reporting/paired.py](../../bench/reporting/paired.py)
- [bench/workloads/ocr/run.py](../../bench/workloads/ocr/run.py)
- [bench/workloads/tts/waveform.py](../../bench/workloads/tts/waveform.py)
- [bench/workloads/asr/served.py](../../bench/workloads/asr/served.py)
- [bench/reporting/cost.py](../../bench/reporting/cost.py)
- [docs/hardware/intel-b70/gemma.md](../hardware/intel-b70/gemma.md)
- [docs/workloads/asr.md](../workloads/asr.md)
- [docs/workloads/tts.md](../workloads/tts.md)
