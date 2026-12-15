# Adani / NVIDIA L40S — inference benchmarks

Proximal · 15 December 2026 · Archived tests through 3 December 2026

[All reports](README.md) · [Standalone PDF](adani-l40s.pdf) · [Combined PDF](benchmark-index.pdf)

<a id="contents"></a>

## Executive summary

One L40S met both timing limits for two tutoring users.
At 16 clients, 395 of 400 short requests met both limits, but none of 58 tutoring turns did.

| Workload | Measured result | Recommended action |
| --- | --- | --- |
| [LLM](#page-2) | At two users, 16 of 16 tutoring turns met both limits. At four users, 21 of 28 did. | Use two users as the reference. Check answer quality when access returns. |
| [OCR](#page-4) | Two workers processed 0.340 pages/s on Nayana. Region character error was 47.51%. | Check missing text and repeat on mixed pages before using this rate. |
| [TTS](#page-5) | All 24 valid BF16 streams stalled. Buffered speech started too late. | Defer live playback. Measure the time between chunks of audio. |
| [ASR](#page-6) | Batch two raised total throughput by 56%. The repeat missed the 2 s target by 0.04 s. | Repeat with two clients and track how many clips finish on time. |

Total throughput covers all clients and GPUs in one run.
Per-stream speed excludes the wait for the first token.
The 95th percentile (p95) describes slower requests.

## Contents

| Page | Section | Topic |
| ---: | --- | --- |
| [02](#page-2) | LLM · Large language models | [Tutoring and short requests](#page-2) |
| [03](#page-3) | LLM · Large language models | [GPU tuning and context length](#page-3) |
| [04](#page-4) | OCR · Optical character recognition | [Page speed and text accuracy](#page-4) |
| [05](#page-5) | TTS · Text to speech | [Streaming and buffered playback](#page-5) |
| [06](#page-6) | ASR · Automatic speech recognition | [Batching and latency](#page-6) |

Archive only.
Hardware access ended before this review.
No new measurements were possible.

<a id="page-2"></a>

## 02 / LLM — Tutoring and short requests

**One L40S met the target for two tutoring users**

Gemma 4 31B completed all 142 tutoring turns on one 48 GB GPU.
Only the two-user test met the response targets.
At 16 clients, 395 of 400 short ShareGPT requests met both timing limits, compared with none of 58 tutoring turns.

### More users raised total output but lowered median stream speed

| Users | Done | In time | Pass rate | Total tok/s | Median tok/s per stream | p95 first (s) | p95/token (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | 16/16 | 100% | 56.8 | 29.3 | 1.18 | 34.15 |
| 4 | 28 | 21/28 | 75% | 99.1 | 26.5 | 3.27 | 39.13 |
| 8 | 40 | 10/40 | 25% | 158.0 | 20.9 | 3.38 | 50.00 |
| 16 | 58 | 0/58 | 0% | 211.5 | 15.1 | 10.57 | 68.71 |

Total tok/s counts output tokens per second across all users on one GPU.
The stream column shows the median speed per completed turn after the first token arrives.
At least 95% of turns had to meet both limits of 3 s to first token and 60 ms per output token.
Errors had to stay below 1%.
The 95th percentile (p95) describes slower requests.

Each level ran for five minutes after warmup.
The tutor used a shared 12,000-token prefix and added 1,000 input and 1,000 output tokens per turn.
It compressed the history at 14,800 tokens.
At four users, seven turns missed at least one limit.

### Short requests met both limits more often at higher loads

| Clients | Completed | Within both limits | Total output tok/s | p95 first (s) | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 100/100 | 100 | 64.0 | 0.350 | 19.95 |
| 4 | 100/100 | 100 | 118.9 | 0.343 | 21.58 |
| 8 | 200/200 | 200 | 213.6 | 0.391 | 24.36 |
| 16 | 400/400 | 395 | 365.8 | 0.457 | 27.87 |

Both tests used vLLM 0.34.0, INT4 weights, prefix caching, 64 sequence slots and a 16,384-token limit.
At 16 clients, 365.8 output tokens/s was the total for all 16 together.
All 800 ShareGPT requests completed.
The run did not establish maximum capacity.

### What to test when access returns

Use the two-client result as a reference for this tutoring profile.
Keep graph execution as the first tuning option.
It more than doubled output speed in a separate controlled test.
Check answer quality before adopting it.
The archive contains no sustained service or validated cost measurement.

**Evidence**
results/final-run-all-20261203/adani · socratic_gemma31b-w4.json, public_gemma31b-w4_sharegpt.json and serve_gemma31b-w4.log.
The tuning comparison uses results/nvidia-l40s/tune-l40s-XFmk.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-3"></a>

## 03 / LLM — GPU tuning and context length

**Graph execution more than doubled throughput**

With the same 32 ShareGPT requests, graph execution raised the mean aggregate rate from 103.3 to 237.4 output tokens/s.
The average of the two run-level p95 completion times fell from 69.66 to 30.75 seconds.
Text changed between runs.

### Both graph runs finished more than twice as fast

| Run order | Done | Total output tok/s | p95 first (s) | p95 total (s) | Text matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager 1 | 32 | 104.1 | 2.86 | 69.21 | 32/32 |
| Graphs 1 | 32 | 233.1 | 3.99 | 31.34 | 15/32 |
| Graphs 2 | 32 | 241.7 | 2.82 | 30.16 | 15/32 |
| Eager 2 | 32 | 102.5 | 2.88 | 70.11 | 27/32 |

Each burst used 32 clients after 16 warmups, 8,039 input and 7,778 output tokens, a 4,096-token limit and 12 GiB of BF16 key-value (KV) cache.
All lengths matched.
Text matches compare exact strings with Eager 1.

Graphs reuse a recorded sequence of GPU operations.
The first graph launch took 90.63 s to initialize.
A cached launch took 11.97 s, compared with 4.47–5.03 s in eager mode.
Burst timing excludes startup.
Only 15 graph responses matched the first eager run exactly.
No reviewer scored answer quality.

### A larger context limit does not predict long-input speed

| Full sequence | Completed | Peak active | Total output tok/s | p95 first (s) | p95 total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 16/16 | 16 | 54.02 | 102.56 | 150.75 |
| 32,768 | 16/16 | 11 | 30.80 | 264.08 | 329.76 |

All 16 requests finished at each length.
At 16,384 tokens, all 16 decoded together for 23.8 s, but the device health record was incomplete.
At 32,768 tokens, at most 11 decoded together.
No request met both latency limits in either test.

In the earlier short-input sweep, the aggregate rates across 32 clients with BF16 cache were 113.7, 104.5 and 104.4 tokens/s at limits of 4K, 8K and 16K.
The FP8 cache delivered 101.0, 101.2 and 101.4.
These settings changed available space.
The prompts stayed short.

An earlier 4K tutoring attempt completed 0 of 6 turns.
A prompt exceeded the server limit before generation.
Exclude that configuration error from speed comparisons.

**Evidence**
results/nvidia-l40s · tune-l40s-XFmk/\*/result.json, nvidia-optimizations.md, gemma-measurements.csv and session-context-\*/context.json.
The 4K client error appears in session-context-4096-TCB2/client.log.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-4"></a>

## 04 / OCR — Page speed and text accuracy

**OCR speed depended on the page set**

Together, two workers processed 0.340 Nayana pages per second with 9.51 s p95 latency.
The final mixed-page test took 82.70 s at p95 with two workers.
Each result describes its own workload.
A single rate would hide the slow pages.

### Two workers gained 9% with Flash Linear Attention

| Decoder and environment | Workers | Pages | Total pages/s | p95 (s) | Region CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Processor | 1 | 20 | 0.174 | 10.24 | 54.42% |
| Processor | 2 | 20 | 0.321 | 10.90 | 54.42% |
| Checkpoint | 1 | 20 | 0.171 | 11.09 | 47.51% |
| Checkpoint | 2 | 20 | 0.312 | 10.59 | 47.51% |
| Checkpoint + FLA | 1 | 20 | 0.138 | 17.78 | 47.51% |
| Checkpoint + FLA | 2 | 20 | 0.340 | 9.51 | 47.51% |

IndicOCR on ten Hindi and ten Kannada Nayana pages.
One trial per setting.
FLA denotes the Flash Linear Attention environment.
Region character error rate (CER) counts missed reference characters as deletions.
Lower is better.

The checkpoint tokenizer reduced region error from 54.42% to 47.51%.
FLA left that score unchanged.
It helped at two workers but slowed one worker.
On 51 isolated Sarvam blocks per language, checkpoint CER was 2.28% for Hindi and 5.30% for Kannada.
Crops omit full-page layout errors.

### Most delays appeared beyond the median in the final suite

| Workers | Finished | Within 15 s | Total pages/s | Median (s) | p95 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25/25 | 16 | 0.043 | 11.54 | 82.72 |
| 2 | 50/50 | 30 | 0.063 | 11.42 | 82.70 |

The suite reused 20 source pages.
At two workers, 20 of 50 requests took longer than 15 s.
The operator stopped the four-worker stage.
Eight workers and batched synthesis were never measured in this suite.

### How to validate document processing

Keep the page list fixed and record layout and recognition time separately.
Report pages that finish within 15 seconds alongside total throughput.
Check missing paragraphs against the reference pages.

**Evidence**
results/nvidia-l40s · media-measurements.csv, comparison.md and nvidia-optimizations.md.
Final trial · results/final-run-all-20261203/adani/ocr.json and trials.tsv.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-5"></a>

## 05 / TTS — Streaming and buffered playback

**Every valid BF16 speech stream stalled**

Indic-Speak returned 12 valid waveforms at each of two loads.
None played without interruption.
Waiting for a complete file avoided stalls, but the first sound arrived too late for a live session.

### Playback requires sound within 1.5 seconds and no stalls

| Indic-Speak mode | Clients | Valid | Total audio s/s | p95 first audio (s) | Stalled |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 stream | 1 | 12/12 | 0.57 | 2.54 | 12 |
| BF16 stream | 2 | 12/12 | 1.11 | 1.89 | 12 |
| FP16 buffered | 1 | 11/12 | 0.41 | 13.64 | 0 |
| FP8 buffered | 1 | 11/12 | 0.30 | 17.71 | 0 |

Total audio s/s divides valid audio seconds across all clients by elapsed seconds.
The first-audio measurement records the first audio chunk.
A listener may hear speech later.
Each row used 12 prompts.

Disabling TF32 in the BF16 waveform client allowed all 12 prompts to complete at two clients.
Every stream stalled.
Buffering avoided stalls but delayed the first sound.
None of these requests met the 1.5 s onset and zero-stall rule.

### Other precision settings also produced stalls

| Stream mode | Clients | Issued / planned | Valid | p95 first audio (s) | Stalled |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 1 | 12/12 | 11 | 2.23 | 11 |
| FP16 | 2 | 6/12 | 5 | 1.73 | 5 |
| FP8 | 1 | 12/12 | 11 | 2.61 | 11 |
| FP8 | 2 | 10/12 | 8 | 3.12 | 8 |

Both two-client trials stopped before issuing every request.
Neither precision setting produced a usable stream.
The first-audio values cover valid outputs only.

### Single-stream generation also fell short

The final native run generated 315.6 seconds of audio in 693.8 seconds across 36 outputs from 12 prompts.
This single stream ran at 0.455 times real time, below the 1.2 target.
Measure playback gaps and time to audible output before expanding the test.

For the next test, keep the same prompts and log when each chunk reaches the playback buffer.
Count both late starts and interruptions before increasing the client count.

**Evidence**
results/nvidia-l40s · media-measurements.csv, nvidia-optimizations.md and comparison.md.
The 3 December suite used results/final-run-all-20261203/adani/tts_hf.json.
The extra FP16 and FP8 rows use the tts-ieee probe and two-user trials.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-6"></a>

## 06 / ASR — Batching and latency

**Batching sped up transcription by 56%**

Across both clients, pairing clips raised total transcription throughput from 15.70 to 24.43 audio seconds per wall second.
Word errors held steady.
With two clips per batch, p95 was 1.96 s in the first run and 2.04 s in the repeat.
Only the first met the two-second target.

### Four clients added delay with little gain

| Clients | Batch | Clips | Total audio s/s | p95 total (s) | On-time tasks |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 200 | 15.75 | 1.82 | 31/41 |
| 2 | 1 | 200 | 15.70 | 3.18 | 23/41 |
| 2 | 2 | 200 | 24.43 | 1.96 | 30/41 |
| 2 | 2 repeat | 200 | 25.09 | 2.04 | — |
| 4 | 2 | 200 | 24.92 | 3.58 | 13/41 |

Indic-Transcribe-Core, FP32.
Total audio s/s divides audio seconds across all clients by elapsed seconds.
Every row completed the same 200 Hindi, Marathi and Kannada clips.
Word error was 14.81% and character error was 7.62%.
On-time tasks require correct entities within 2 s on a provisional 41-clip Hindi subset.
A dash means unreported.

### At batch one, lower precision did not meet the two-client target

| Weights | Clients | Clips | Total audio s/s | p95 (s) | Word error | On-time tasks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2 | 200 | 15.70 | 3.18 | 14.81% | 23/41 |
| FP16 | 2 | 200 | 16.33 | 3.01 | 14.81% | 24/41 |
| BF16 | 2 | 200 | 16.83 | 3.00 | 14.79% | 23/41 |

The same 200 clips and 41-clip task subset allow a comparison across precisions.
The FP32 row repeats the baseline above.

### A separate replay used longer recordings

The later Hugging Face test processed 406 joined utterances at 16.98 audio seconds per elapsed second.
Its 30-utterance sample had a p95 latency of 2.08 s and a 13.96% word error rate.
Joining clips changes the input lengths and the work per request.

Repeat batch two on the original 200 clips with a fresh server.
The two p95 results were only 0.08 s apart but fell on opposite sides of the target.

**Evidence**
results/nvidia-l40s · media-measurements.csv, nvidia-optimizations.md and comparison.md.
The 3 December suite used results/final-run-all-20261203/adani/asr.json.

[Back to contents](#contents) · [All reports](README.md)
