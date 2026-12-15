# Adani / NVIDIA L40S — inference benchmarks

Proximal · 15 December 2026 · Benchmarks through 3 December 2026

[Contents](#report-contents) · [Open PDF](adani-l40s.pdf)

## Executive summary

On one NVIDIA L40S, Proximal more than doubled Gemma’s output rate on short requests.
Batching speech recordings increased transcription throughput by 56% with the same word error rate.

| Workload | Measured result | Quality and timing |
| --- | --- | --- |
| [LLM](#page-3) | Graph execution raised Gemma throughput from 103.3 to 237.4 output tokens/s on 32 requests. | Average p95 completion time fell 56%. Text varied across runs. The test did not score answer quality. |
| [OCR](#page-4) | With two workers, Flash Linear Attention raised throughput 9% to 0.340 pages/s on Nayana. | The checkpoint tokenizer reduced region character error from 54.42% to 47.51%. |
| [TTS](#page-5) | Two clients generated valid audio for all 12 prompts at a combined 1.11× real time. | Every stream stalled. Buffering prevented stalls but delayed the first sound. |
| [ASR](#page-6) | At two clients, batching increased total throughput from 15.70 to 24.43 audio seconds per second. | Word error held at 14.81%. With two clips per batch, p95 was 1.96 s and 2.04 s in the two runs. |

Total throughput covers all clients and GPUs in one run.
Per-stream speed excludes the wait for the first token.
The 95th percentile (p95) describes slower requests.

<a id="report-contents"></a>

## Contents

| Page | Section | Topic |
| ---: | --- | --- |
| [02](#page-2) | LLM · Large language models | [Tutoring and short requests](#page-2) |
| [03](#page-3) | LLM · Large language models | [GPU tuning and context length](#page-3) |
| [04](#page-4) | OCR · Optical character recognition | [Page speed and text accuracy](#page-4) |
| [05](#page-5) | TTS · Text to speech | [Streaming and buffered playback](#page-5) |
| [06](#page-6) | ASR · Automatic speech recognition | [Batching and latency](#page-6) |

Proximal measured each workload separately on one 48 GB NVIDIA L40S GPU.
The percentage gains compare settings on identical inputs.

<a id="page-2"></a>

## 02 / LLM — Tutoring and short requests

**One L40S met the target for two tutoring users**

Gemma 4 31B completed all 142 tutoring turns on one 48 GB GPU.
At two users, all 16 turns met both timing limits.
At four users, 21 of 28 did.
Only the two-user test met the 95% target.

### Total output rose as individual streams slowed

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

### Short requests met both timing limits in 795 of 800 cases

| Clients | Completed | Within both limits | Total output tok/s | p95 first (s) | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 100/100 | 100 | 64.0 | 0.350 | 19.95 |
| 4 | 100/100 | 100 | 118.9 | 0.343 | 21.58 |
| 8 | 200/200 | 200 | 213.6 | 0.391 | 24.36 |
| 16 | 400/400 | 395 | 365.8 | 0.457 | 27.87 |

Both tests used vLLM 0.34.0, INT4 weights, prefix caching, 64 sequence slots and a 16,384-token limit.
All 800 ShareGPT requests completed.
The 365.8 output tokens/s at the highest load covers all 16 clients.

### At 16 clients, short requests and tutoring had different wait times

At 16 clients, 395 of 400 short requests met both timing limits, compared with none of 58 tutoring turns.
The p95 wait for the first token was 0.457 s on short requests and 10.57 s in tutoring sessions.
The short test measured a fixed number of requests.
Sustained capacity and operating costs were outside its scope.

**Evidence**
Proximal, 3 December 2026.
Gemma 4 31B on the Adani L40S.
The session test measured four levels of concurrency.
The short-request test used ShareGPT and counted only generated tokens.

[Back to contents](#report-contents)

<a id="page-3"></a>

## 03 / LLM — GPU tuning and context length

**Graph execution delivered 2.30× the output rate**

With the same 32 ShareGPT requests, the average across two runs rose from 103.3 to 237.4 output tokens/s.
The mean of the two p95 completion times fell from 69.66 to 30.75 seconds, a 56% reduction.

### The same GPU generated 7,778 tokens in each run

| Run order | Done | Total output tok/s | p95 first (s) | p95 total (s) | Text matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager 1 | 32 | 104.1 | 2.86 | 69.21 | 32/32 |
| Graphs 1 | 32 | 233.1 | 3.99 | 31.34 | 15/32 |
| Graphs 2 | 32 | 241.7 | 2.82 | 30.16 | 15/32 |
| Eager 2 | 32 | 102.5 | 2.88 | 70.11 | 27/32 |

Eager mode launched GPU operations individually.
Graph mode replayed a recorded sequence.
Each run used 32 clients after 16 warmup requests, 8,039 input tokens, a 4,096-token limit and 12 GiB of BF16 key-value cache.
Response lengths matched across runs.

The first graph launch took 90.63 s to initialize.
A cached launch took 11.97 s, compared with 4.47–5.03 s in eager mode.
Throughput excludes startup.
In each graph run, 15 of 32 responses matched the first eager run word for word.
Exact matches measure consistency.
The test did not score answer quality.

### Long inputs reduced the number of simultaneous requests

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

A separate tutoring test with a 4,096-token limit completed 0 of 6 turns.
A prompt exceeded the limit before generation, so that test contributed no throughput measurement.

**Evidence**
Proximal, Gemma 4 31B tuning trials.
The four ShareGPT runs used vLLM 0.34.0, INT4 weights, BF16 activations, greedy decoding and fixed output lengths.
The context tests used separate workloads.

[Back to contents](#report-contents)

<a id="page-4"></a>

## 04 / OCR — Page speed and text accuracy

**Two OCR workers processed 9% more pages per second**

On 20 Nayana pages, Flash Linear Attention raised total throughput from 0.312 to 0.340 pages/s with two workers.
The p95 page time fell from 10.59 to 9.51 seconds.
Both runs had a region character error rate of 47.51%.

### The tokenizer improved accuracy across both worker counts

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

With the checkpoint tokenizer, the character error rate fell by 6.91 percentage points, from 54.42% to 47.51%.
Flash Linear Attention left this score unchanged.
It raised throughput with two workers but reduced it with one worker.

### On mixed pages, 30 of 50 requests finished within 15 seconds

| Workers | Finished | Within 15 s | Total pages/s | Median (s) | p95 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25/25 | 16 | 0.043 | 11.54 | 82.72 |
| 2 | 50/50 | 30 | 0.063 | 11.42 | 82.70 |

The mixed-page test reused 20 source pages.
With two workers, half the requests finished in 11.42 seconds or less, but p95 reached 82.70 seconds.
The four-worker trial stopped before completion.

### Isolated text was easier to recognize than full pages

On 51 isolated Sarvam blocks per language, the checkpoint tokenizer recorded character error rates of 2.28% for Hindi and 5.30% for Kannada.
These crops bypassed page layout detection.
The full-page tests also counted text missed during detection.
The two datasets differed, so the error gap cannot be attributed to layout alone.

**Evidence**
Proximal, IndicOCR trials.
Nayana supplied ten Hindi and ten Kannada pages.
Sarvam supplied isolated text blocks.
The 3 December mixed-page run measured 25 requests per worker.

[Back to contents](#report-contents)

<a id="page-5"></a>

## 05 / TTS — Streaming and buffered playback

**All 24 BF16 outputs were valid, but playback stalled**

With two clients, Indic-Speak generated a combined 1.11 seconds of audio per second.
All 12 prompts produced valid audio.
Every stream stalled, even though total generation exceeded the playback rate of one stream.

### Buffering eliminated stalls but delayed the first sound

| Indic-Speak mode | Clients | Valid | Total audio s/s | p95 first audio (s) | Stalled |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 stream | 1 | 12/12 | 0.57 | 2.54 | 12 |
| BF16 stream | 2 | 12/12 | 1.11 | 1.89 | 12 |
| FP16 buffered | 1 | 11/12 | 0.41 | 13.64 | 0 |
| FP8 buffered | 1 | 11/12 | 0.30 | 17.71 | 0 |

Total audio s/s divides valid audio seconds across all clients by elapsed seconds.
First audio marks the arrival of the first chunk, which can contain silence.
Each row used 12 prompts.

The BF16 tests ran with TF32 disabled in the waveform client.
At two clients, p95 time to the first audio chunk was 1.89 s.
The buffered trials had no stalls, but their p95 first-audio times exceeded 13 s.
No request met both playback targets of audible speech within 1.5 s and zero stalls.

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

### Single-stream generation reached 0.455× real time

In a separate test, the native speech pipeline generated 315.6 seconds of audio in 693.8 seconds across 36 outputs from 12 prompts.
The measured rate was below the 1.2× target.

The two-client rate combines both streams.
It describes total work completed.
The stall count measures whether each stream delivered audio in time for uninterrupted playback.

**Evidence**
Proximal, Indic-Speak playback trials with one and two clients.
The 3 December native test generated complete audio files in three passes over the same 12 prompts.

[Back to contents](#report-contents)

<a id="page-6"></a>

## 06 / ASR — Batching and latency

**Batching increased transcription throughput by 56%**

With two clients, processing two clips per batch raised total throughput from 15.70 to 24.43 audio seconds per elapsed second.
Word error held at 14.81%.
The p95 response time fell from 3.18 to 1.96 seconds.

### Batching brought seven more Hindi tasks within the time limit

| Clients | Batch | Clips | Total audio s/s | p95 total (s) | On-time tasks |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 200 | 15.75 | 1.82 | 31/41 |
| 2 | 1 | 200 | 15.70 | 3.18 | 23/41 |
| 2 | 2 | 200 | 24.43 | 1.96 | 30/41 |
| 2 | 2 repeat | 200 | 25.09 | 2.04 | — |
| 4 | 2 | 200 | 24.92 | 3.58 | 13/41 |

Indic-Transcribe-Core used FP32 weights.
Each row covered the same 200 Hindi, Marathi and Kannada clips.
Total audio s/s includes all clients.
Word error was 14.81% and character error was 7.62%.
On-time tasks required correct entities within 2 s on a provisional 41-clip Hindi subset.
A dash means unreported.

At two clients, the number of correct, on-time tasks rose from 23 to 30 of 41.
The repeat reached 25.09 audio seconds per second, but p95 was 2.04 s.
Only the first of the two batch runs met the 2 s latency target.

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

**Evidence**
Proximal, Indic-Transcribe-Core.
The service tests measured individual clips.
The 3 December Hugging Face run measured joined recordings, with latency and accuracy scored on 30 utterances.

[Back to contents](#report-contents)
