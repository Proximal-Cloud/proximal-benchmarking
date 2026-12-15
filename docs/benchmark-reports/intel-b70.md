# Intel / Arc Pro B70 — inference benchmarks

Proximal · 15 December 2026 · November – 15 December 2026

[Contents](#report-contents) · [Open PDF](intel-b70.pdf)

## Executive summary

Two of three short transcription trials passed in isolation.
The longer test stopped after 569 of 894 planned clips.
All four GPUs logged resets, so these tests cannot establish reliable service capacity.

| Workload | Measured result | What the test established |
| --- | --- | --- |
| [LLM](#page-4) | Gemma finished 4 of 10 turns in the two-user replay. Two met both timing limits. | The earlier two-user result did not repeat. Four users missed both limits in November. |
| [OCR](#page-8) | A 512-token crop limit cut word error by 10.16 points in Hindi and 16.14 in Kannada. | Splitting paragraphs did not improve word error at that limit on the 20 new pages. |
| [TTS](#page-11) | None of 192 requests met both playback limits. Two prompts caused all 27 incomplete outputs. | All 82 valid streams stalled, even with a 500 ms playback buffer. |
| [ASR](#page-14) | Two isolated launches completed 200/200 clips at 23.92 and 24.13 audio s/s in total. | The failed trial returned 164/200 transcripts. All 564 transcripts matched earlier outputs. |

Total throughput covers all clients and GPUs in one run.
Per-stream speed excludes the wait for the first token.
The 95th percentile (p95) describes slower requests.

<a id="report-contents"></a>

## Contents

| Page | Section | Topic |
| ---: | --- | --- |
| [02](#page-2) | LLM · Large language models | [Short requests and peak throughput](#page-2) |
| [03](#page-3) | LLM · Large language models | [Context length and memory](#page-3) |
| [04](#page-4) | LLM · Large language models | [Tutoring and request queues](#page-4) |
| [05](#page-5) | LLM · Large language models | [GPU activity and scheduling](#page-5) |
| [06](#page-6) | LLM · Large language models | [GPU memory during tutoring](#page-6) |
| [07](#page-7) | OCR · Optical character recognition | [Decoding and page layout](#page-7) |
| [08](#page-8) | OCR · Optical character recognition | [Unseen pages and reading order](#page-8) |
| [09](#page-9) | OCR · Optical character recognition | [Multilingual page quality](#page-9) |
| [10](#page-10) | TTS · Text to speech | [Streaming and buffered playback](#page-10) |
| [11](#page-11) | TTS · Text to speech | [Playback gaps and speech content](#page-11) |
| [12](#page-12) | TTS · Text to speech | [Decoder placement and queue time](#page-12) |
| [13](#page-13) | ASR · Automatic speech recognition | [Batching and service latency](#page-13) |
| [14](#page-14) | ASR · Automatic speech recognition | [Service reliability under repeat load](#page-14) |
| [15](#page-15) | ASR · Automatic speech recognition | [What GPU utilization can hide](#page-15) |
| [16](#page-16) | ASR · Automatic speech recognition | [Multilingual speech quality](#page-16) |
| [17](#page-17) | ASR · Automatic speech recognition | [Error patterns by language](#page-17) |
| [18](#page-18) | Notes · Technical notes | [Hardware and reliability](#page-18) |
| [19](#page-19) | Notes · Technical notes | [Conclusions and remaining evidence](#page-19) |

The workstation has four 32 GB GPUs.
Tests used different card counts.
See the reliability notes for resets.

<a id="page-2"></a>

## 02 / LLM — Short requests and peak throughput

**Four GPUs reached 698 tokens/s at 512 clients**

At 128 clients, splitting Gemma 4 31B across four cards produced 564.7 output tokens/s in total.
This was 46% above the faster two-card run.
Doubling the load twice raised throughput another 24%, but p95 time to first token rose from 20.82 to 132.69 seconds.

### Four-way tensor parallelism led on the same 128 requests

| Layout | Done | Total output tok/s | p95 first (s) | p95 total (s) |
| --- | ---: | ---: | ---: | ---: |
| Two cards, run 1 | 128 | 369.3 | 30.24 | 70.17 |
| Two cards, run 2 | 128 | 386.2 | 27.71 | 69.25 |
| Two pipeline stages | 128 | 261.3 | 39.89 | 100.13 |
| Two model copies | 128 | 372.6 | 52.46 | 64.39 |
| Four cards, one model | 128 | 564.7 | 20.82 | 47.62 |

The last three rows use four GPUs.
All rows used INT4 weights, FP16 activations and cache, a 4,096-token limit and decode graphs.
Total cache was 24 GiB except for the two copies, which shared a 12 GiB budget.
Two-card runs reused one server.

### Higher rates came with a longer wait

| Offered clients | Done | Total output tok/s | p95 first (s) | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 564.7 | 20.82 | 47.62 |
| 256 | 256 | 656.4 | 57.82 | 80.87 |
| 512 | 512 | 697.7 | 132.69 | 155.05 |

Each load ran once after warmup.
Larger bursts added prompts.
At 256 clients the pipeline finished 186/256.
At 512, two model copies finished 124/512.
The four-way split finished all requests.
At the highest load, 26 of 512 answers contained only whitespace or were empty.

### A separate check exposed the limits of forced output

The burst fixed response lengths and disabled normal stopping.
A separate chat test used normal stopping and returned 128/128 correct sums.
Addition is a narrow check.
The tutoring replay stopped before the planned check of explanations with normal stopping.
The addition score cannot establish tutoring quality.

On two cards, FP16 cache delivered 369.3 and 386.2 tokens/s versus 55.3 and 57.3 with FP8 cache at 128 clients.
Both passed the addition check.
Selective decode graphs averaged 2.7% above eager FP16 across two trials each.
Each pair shared a server.
The 2.7% difference lacks independent launches.

**Evidence**
Base folder results/intel-benchmark/ · gemma-four-b70-20261202/results.md and tp4/load-\*.json, gemma-tuning-IWGuns/results.md and all-gemma-stats.md.
The layout comparison ran on Intel LLM Scaler.

[Back to contents](#report-contents)

<a id="page-3"></a>

## 03 / LLM — Context length and memory

**8 GiB per card preserved host memory**

With 8 GiB of key-value (KV) cache per GPU, the four GPUs together delivered 85.87 output tokens/s across 64 long requests.
Reserving 12 GiB raised the rate to 89.37, but peak swap use rose from 0.16 to 9.34 GiB.
The 8 GiB setting preserved 96% of the higher rate.

### Available memory fell sharply above 8 GiB per GPU

| KV GiB/card | Peak active | Total output tok/s | p95 total (s) | Min. RAM (GiB) | Swap (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 15 | 84.29 | 193.45 | 43.06 | — |
| 8 | 20 | 85.87 | 189.95 | 43.15 | 0.16 |
| 10 | 26 | 88.63 | 183.93 | 2.96 | 0.32 |
| 12 | 31 | 89.37 | 182.33 | 0.23 | 9.34 |

Gemma 4 31B on four GPUs, upstream vLLM 0.35.0+xpu, eager mode, INT4 weights, FP16 KV, 64 sequence slots and a 1,024-token scheduler budget.
Each request used 8,192 input and 256 output tokens.
RAM and swap cover startup and load.

At 12 GiB, doubling the scheduler budget to 2,048 tokens reduced output to 87.29 tokens/s.
All six completed cache and scheduler trials logged zero preemptions and no Xe reset or host memory kill.
The lowest available RAM in the 8, 10 and 12 GiB runs came 4, 3 and 29 s before the first load step.
The pressure began during startup.
These host samples cannot identify the allocator.

### With 8 GiB, extra clients mostly waited

| Clients | Finished | Peak active | Peak KV use | Total output tok/s | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 16 | 77.83% | 82.57 | 49.59 |
| 32 | 32 | 20 | 96.76% | 84.68 | 96.45 |
| 64 | 64 | 20 | 96.76% | 85.87 | 189.95 |

All 112 requests completed.
Going from 16 to 64 clients raised output by 4%, while p95 completion time grew 3.8 times.
Each step admitted work for 40 s, then drained the queue.
The 8 GiB trial used three steps.
The other trials used nine.
Each setting ran once.

### A context limit is different from an actual request length

In earlier two-card FP8 cache tests, all 16 full-length requests decoded concurrently at both 16,384 and 32,768 tokens.
The respective p95 first-token waits were 50.3 minutes and 3.07 hours.
These runs establish that the sequences fit.
They do not qualify interactive use.

**Evidence**
Intel results · gemma-tp4-kv12-2048-UGK2EO/kv-comparison.csv and host-memory.csv aligned with stages.csv for kv8-1024-9jVawO, kv10-1024-1hWzSM and kv12-1024-wmKYx6.
Swap from host-pressure.csv.
Long contexts from gemma-context16-FariPj.

[Back to contents](#report-contents)

<a id="page-4"></a>

## 04 / LLM — Tutoring and request queues

**A two-user pass did not repeat**

In November, two users met both timing limits.
At four users, no turn met both.
In December, a two-user replay ended after a GPU reset.
The November rates below describe completed tests.

### November · Gemma 4 31B with conversation history

| Users | Turns | Total tok/s | Median tok/s per stream | p95 first (s) | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12 | 28.7 | 19.5 | 2.62 | 8.68 |
| 4 | 16 | 38.7 | 14.1 | 5.25 | 13.20 |

Totals cover both GPUs and all users.
Each stream rate counts output tokens per second after the first token arrives.
The median covers completed turns.
Gemma used a 4K limit, 128 output tokens per turn and BF16 cache.
Only the two-user run met the 3 s first-token target.

At least 95% of turns had to start within 3 s and average at most 60 ms per subsequent token.
At two users, 12/12 turns passed and p95 time per output token was 57.4 ms.
At four, 0/16 passed and p95 reached 82.8 ms.

### 15 December · Two users on GPUs 2 and 3

The server failed 27.8 s into the 60 s window.
Four of ten turns finished.
Only two of ten met both timing limits.
The client reported lost connections after the reset on GPU 2.
The four-user replay did not start.
No throughput is reported for this partial run.

Both dates used the Socratic client, seed 7, 2,560 system tokens, 192 new input tokens per turn and history compaction at 3,328 tokens.
The replay used INT4 weights, BF16 activations and cache, 6 GiB of cache per card and eager execution.
The earlier pair used GPUs 0 and 2.
At most two requests ran and one waited in the replay.
Sampled cache use peaked at 21.3%.

### Qwen ran at most 17 requests at once

| Clients | Done | Peak running | Peak KV use | Total output tok/s | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 32 | 16 | 91.07% | 161.54 | 37.15 |
| 24 | 40 | 17 | 96.79% | 160.82 | 53.12 |
| 32 | 48 | 17 | 96.79% | 164.36 | 62.01 |

Second run, Qwen3-4B BF16 on one B70.
Total output covers all clients.
At 32 clients, only 17 ran at once.
Each request used 8,192 input and 256 output tokens.
The cache had 147,776 slots.
Seventeen requests require 143,616 slots before any reuse.
Eighteen require 152,064.

**Evidence**
gemma-context-ydBzOn/4096/socratic-2.json and 4096-ramp/socratic-4.json · intel-close-20261215-r1/tutor3/2.json and tutor3.kernel · qwen-step-load-1duV5X/combined-steps.csv.

[Back to contents](#report-contents)

<a id="page-5"></a>

## 05 / LLM — GPU activity and scheduling

**At 64 clients, only 20 requests ran at once**

Four GPUs split one Gemma model.
The scheduler kept active requests in the key and value cache.
Once that cache was nearly full, more clients spent time waiting for a slot.

### Three consecutive loads on the same server

![Four synchronized traces show GPU compute, KV cache use, running requests and waiting requests. Cache use reached 96.8% at 32 and 64 clients.](figures/intel-queue.png)

Time starts when the first load began.
Each step admitted requests for 40 seconds and then drained the queue.
The top trace averages compute utilization across the cards by second.
The other traces show server counters.
Each row has its own vertical scale.

### How to read the queue

At 32 and 64 clients, the server peaked at 20 active requests and 96.76% cache use.
Doubling the load raised total output from 84.68 to 85.87 tokens/s.
The p95 completion time rose from 96.45 to 189.95 seconds.

GPU compute measures engine activity.
Cache use describes the share of the reserved KV pool occupied by requests.
It does not measure all device memory.
The scheduler reported zero preemptions.

**Evidence**
10 December · gemma-tp4-kv8-1024-9jVawO · xpu.csv, stages.csv and vllm-metrics.csv.
Gemma 4 31B, four B70s, 8 GiB of cache per card, 8,192 input and 256 output tokens per request.

[Back to contents](#report-contents)

<a id="page-6"></a>

## 06 / LLM — GPU memory during tutoring

**Memory stayed allocated between compute bursts**

The two GPUs reserved memory as the server started.
Compute activity rose during warmup and tutoring.
Near the end of the trace, the driver reset GPU 2 and the service disconnected.

### 15 December · Startup through shutdown

![On the two B70 cards, memory rose before sustained compute. GPU 2 reset about 167 seconds after capture began. Host memory fell and recovered on shutdown.](figures/intel-gemma.png)

Seconds from the first device sample.
The two upper traces show memory in use on each GPU.
Host RAM shows memory still available to the operating system.
All traces share one clock.

### Device memory and the token cache measure different things

GPU memory use peaked at 17.83 GiB on card 2 and 17.63 GiB on card 3.
It includes model weights, the reserved token cache and other allocations.
The server used at most 21.3% of its KV pool.

Available host memory stayed above 16 GiB.
These measurements do not explain the reset.
The hardware log records a timed-out compute job at 08:27:02 UTC.

**Evidence**
[Intel run ledger](intel-runs.csv) · 15 December · intel-close-20261215-r1/tutor3.csv, tutor3.mem, tutor3.metrics and tutor3.kernel.
XPU Manager sampled the Intel GPUs about once per second.
Host samples were about two seconds apart.

[Back to contents](#report-contents)

<a id="page-7"></a>

## 07 / OCR — Decoding and page layout

**The decoder changed accuracy at equal speed**

Converting the same generated tokens with the checkpoint decoder cut Hindi word error from 99.46% to 7.55% on isolated blocks.
On full pages, both decoders ran at 0.283 pages/s with one worker.
Layout remained a major source of error.

### A controlled change to the text decoder

| Sarvam blocks | Blocks | Processor WER | Checkpoint WER | Processor CER | Checkpoint CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 51 | 99.46% | 7.55% | 20.06% | 2.28% |
| Kannada | 51 | 99.49% | 16.70% | 18.81% | 5.26% |

WER and CER measure word and character error rates.
Both decoders received identical token IDs, with 512 tokens allowed per crop.
The checkpoint decoder restored word boundaries and byte sequences.
These crops bypass page layout.

### One worker completed the page test twice

| Workers | Crop batch | Completed | Total pages/s | p95 page (s) | Region CER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 20/20 | 0.283 | 6.02 | 47.48% |
| 1 | 8 | 20/20 | 0.290 | 5.92 | 47.48% |
| 2 | 4 | 20/20 | 0.364 | 11.69 | 47.51% |
| 2 | 8 | 11/20 | — | — | — |

Nayana Natural, ten Hindi and ten Kannada pages, checkpoint decoder, 128 tokens per crop.
The last run stopped after a GPU reset.
Region CER counts characters in missed reference regions as deletions.

The detector matched 42 of 87 Hindi paragraphs and 33 of 56 Kannada paragraphs.
When the recognizer received the reference boxes directly, CER was 12.06% and 14.12%.
This control isolates recognition.
It excludes detection and reading order.

### Splitting large boxes helped mainly on Hindi pages

| Language | Changed pages | Original page WER | Split page WER | Change in points |
| --- | ---: | ---: | ---: | ---: |
| Hindi | 3/10 | 59.32% | 50.55% | −8.77 |
| Kannada | 2/10 | 55.66% | 55.11% | −0.55 |

The pilot split boxes at large gaps in the text.
The same pages helped define the rule.
The next test used different documents and the same split rule.
On the three changed Hindi pages alone, raising the limit from 128 to 512 cut unsplit word error from 71.17% to 26.02%.

**Evidence**
Base folder results/intel-benchmark/ · indic-ocr-WI4Y9n/DECODER-LAYOUT.md, paragraph-pilot/PARAGRAPH-BOUNDARIES.md in that folder and b70-media-overnight-20261202/results.md.
The overnight incomplete trial issued 12 pages.

[Back to contents](#report-contents)

<a id="page-8"></a>

## 08 / OCR — Unseen pages and reading order

**Longer crops helped more than splitting boxes**

Raising the limit from 128 to 512 tokens per crop reduced word error by 10.16 percentage points in Hindi and 16.14 in Kannada on unseen pages.
Splitting boxes gave no further reduction at 512.

### Original detector boxes · Lower word error is better

![Word error fell from 59.83% to 49.67% for Hindi and from 58.98% to 42.83% for Kannada at the longer crop limit.](figures/intel-ocr.png)

| Language | Limit | Boxes | Changed | Matched | Page WER | Page CER |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Hindi | 128 | Original | 0 | 34/92 | 59.83% | 50.59% |
| Hindi | 128 | Split | 0 | 34/92 | 59.83% | 50.59% |
| Hindi | 512 | Original | 0 | 34/92 | 49.67% | 44.84% |
| Hindi | 512 | Split | 0 | 34/92 | 49.67% | 44.84% |
| Kannada | 128 | Original | 0 | 22/45 | 58.98% | 47.70% |
| Kannada | 128 | Split | 1 | 23/45 | 58.49% | 47.20% |
| Kannada | 512 | Original | 0 | 22/45 | 42.83% | 28.78% |
| Kannada | 512 | Split | 1 | 23/45 | 42.83% | 28.78% |

Ten new documents per language, selected by ID hash after excluding the pilot.
One BF16 recognizer on GPU 3 processed eight crops per batch.
Both arms used the same detector output.
Changed counts pages with splits.

### Unmatched paragraphs accounted for 97% of region edits

Only 56 of 137 paragraphs matched at 512 tokens with original boxes.
Unmatched paragraphs accounted for 9,026 of 9,263 region character edits.
The text may still appear elsewhere on the page.

The scorer pairs boxes once at 50% or greater intersection over union.
It counts unmatched characters as deletions.
Page scores use normalized Markdown.

### Reading order among matched paragraphs

The original boxes reversed 0 of 93 Hindi pairs and 1 of 36 Kannada pairs.
Splitting left 1 reversal in 38 Kannada pairs.
Counts exclude unmatched paragraphs and missing or tied order labels.

**Evidence**
[Intel run ledger](intel-runs.csv) · 15 December · intel-close-20261215-r1/nay/scores.json · NayanaOCRBench Natural 2684870a · IndicOCR cd50d301 · scores use the original paragraph rule and the checkpoint decoder.

[Back to contents](#report-contents)

<a id="page-9"></a>

## 09 / OCR — Multilingual page quality

**The expanded test stopped after 117 pages**

The original pilot covered 99 images.
The larger test added 100 distinct printed pages before GPU 0 reset.
The combined evidence covers 199 unique images across both tests.

### The OCR pilot sampled three images per language

| Page set | Scored | Languages | Word edits | Word error | Char. error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Handwriting | 33/550 | 11 | 335 | 26.48% | 9.41% |
| Print | 66/500 | 22 | 6,670 | 47.81% | 42.36% |

All 99 pages produced text.
The pilot used the three lowest path hashes in each language and subset.
It excluded 44 PDFs compiled from the printed pages.
Full-page scoring counts formatting, punctuation and reading order.
Handwriting references are the text writers were asked to copy.

### 15 December · Coverage of the expanded test

| Subset | Scored | Words | Word edits | Word error | Char. error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot pages revisited | 17 | 3,155 | 2,103 | 66.66% | 63.17% |
| Additional print pages | 100 | 21,207 | 8,857 | 41.76% | 38.28% |

The test started with print.
One of the 100 new pages produced no text.
The three workers recorded 40, 37 and 40 pages before the test stopped.
None reached handwriting.
These early rows do not represent the full dataset.

The cumulative coverage is 166 of 500 printed pages and 33 of 550 handwritten pages.
The 17 repeated pages count once.
No full-set rate is available.

### What the scores include

IndicOCR used the checkpoint tokenizer, BF16 recognition, eight crops per batch and 128 new tokens per crop.
The scorer compared full-page Markdown with the supplied reference after Unicode and whitespace normalization.
Punctuation, formatting and page order affect the score.

The pilot used GPU 2 while ASR ran on GPU 0.
The expanded test divided the 1,050 images among GPUs 0, 2 and 3 with one worker per card.
ASR ran on GPU 1.

**Evidence**
Bodhan indic-ocr-sample-data 8e0908e305650cb9 · IndicOCR cd50d301d0e17e8e · bodhan-eval-Yqw7ii/ocr.jsonl and intel-close-20261215-r1/ocr0–2.jsonl.
The split uses dataset-relative image paths.

[Back to contents](#report-contents)

<a id="page-10"></a>

## 10 / TTS — Streaming and buffered playback

**No request met both playback targets**

Two four-card trials produced 165 valid waveforms in 192 attempts.
All 82 valid streams stalled.
The 83 buffered outputs played without stalls, but every one started after the 1.5-second limit.
Faster generation alone did not solve delivery.

### Repeated loads with the same 12 prompts per row

| Mode | Users | Valid 1 / 2 | Onset 1 (s) | Onset 2 (s) | Total audio 1 (×) | Total audio 2 (×) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stream | 1 | 10 / 10 | 1.89 | 1.82 | 0.26 | 0.27 |
| Stream | 2 | 10 / 10 | 9.20 | 2.14 | 0.39 | 0.44 |
| Stream | 4 | 10 / 10 | 2.41 | 2.33 | 0.50 | 0.53 |
| Stream | 8 | 11 / 11 | 2.66 | 2.69 | 0.91 | 0.92 |
| Buffered | 1 | 10 / 10 | 13.11 | 12.41 | 0.29 | 0.30 |
| Buffered | 2 | 10 / 10 | 12.80 | 12.18 | 0.50 | 0.53 |
| Buffered | 4 | 10 / 10 | 12.83 | 12.92 | 0.78 | 0.85 |
| Buffered | 8 | 11 / 12 | 15.37 | 17.35 | 1.06 | 2.47 |

Columns 1 and 2 refer to the original run and repeat.
Onset is p95 time to audible sound among valid waveforms.
Each total divides valid audio seconds across all users by elapsed seconds, including time on failures.
Each run issued 12 requests at each setting.

At eight buffered users, one additional completion raised valid audio from 66.05 to 77.48 s.
Elapsed time fell from 62.02 to 31.33 s.
This explains why the rate more than doubled while p95 onset worsened.
Across both trials, 27 requests hit the generation limit.

### The service missed its target with memory available

Indic-Speak ran across four B70s with FP16 and vLLM 0.35.0+xpu.
One CPU decoder generated 24 kHz audio.
The playback buffer held 250 ms.
Peak cache use stayed below 6.3% and host memory available stayed above 42 GiB.
Neither capture recorded a GPU reset or a host memory kill.

A separate two-client test put the waveform decoder on another GPU.
Together the clients received 1.59 and 1.61 audio seconds per wall second.
Both runs completed 11/12 prompts and every valid stream stalled.
The repeat logged a reset.

### How the buffer affected playback

Replaying the recorded arrival times with a 500 ms buffer still left all 82 valid streams with stalls.

**Evidence**
Base folder results/intel-benchmark/ · tts-tp4-waveform.md, indic-tts-tp4-load-8TMc1N/all-levels.csv, indic-tts-repeat-V8TPWn/comparison.csv and report.md.
Earlier split-device trials appear in b70-media-overnight-20261202/results.md.

[Back to contents](#report-contents)

<a id="page-11"></a>

## 11 / TTS — Playback gaps and speech content

**Two prompts accounted for all 27 failures**

The generation limit cut off two English prompts in 15 of 16 and 12 of 16 attempts.
Even when the model finished, the stream usually delivered each chunk too late to sustain playback.

### Typical chunks contained 341 ms of audio

![At one, two, four and eight clients both p95 gaps exceeded the 341 ms of audio in the preceding chunk. The first run rose from 602 to 998 ms.](figures/intel-gaps.png)

Of 1,208 intervals between chunks, 1,170 exceeded the previous chunk’s playback duration.
Each of those preceding chunks held 8,192 samples at 24 kHz.
Gaps measure the entire delivery path.
They include token generation and waveform decoding.

Nearest-rank p95 across valid streams.
The first and second trials contained 603 and 605 gaps.
At eight clients, the median total stall per stream was 5.78 and 5.27 s.

### Speech recognition check on all 165 valid recordings

| Language | Prompts | Valid / issued | Words | Word edits | Word error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 6 | 96/96 | 1,344 | 98 | 7.29% |
| English | 5 | 53/80 | 907 | 98 | 10.80% |
| Kannada | 1 | 16/16 | 80 | 16 | 20.00% |
| All | 12 | 165/192 | 2,331 | 212 | 9.09% |

The test compared the input text with transcripts from Indic-Transcribe-Core e083ab7d on CPU in FP32.
It used the prompt language and normalized case, punctuation and whitespace.
The scores combine synthesis and recognition errors.

The same 12 prompts appeared at four client counts in both delivery modes and both runs.
The Kannada result covers a single sentence.
Incomplete recordings count as failures and have no transcription score.
There was no human listening panel.

**Evidence**
Indic-Speak 76e0814 · indic-tts-tp4-CkVucl and indic-tts-tp4-load-8TMc1N with repeat V8TPWn.
Timing from requests.jsonl.
Transcription scores from intel-close-20261215-r1/archived/quality.json.

[Back to contents](#report-contents)

<a id="page-12"></a>

## 12 / TTS — Decoder placement and queue time

**GPU placement cut waveform decoding time**

Two clients replayed the same sequence of decoder calls on the CPU and GPU.
The GPU finished the first pass in 1.97 s and the second in 0.90 s.
The four-thread CPU needed more than 15 s in both passes.

### One decoder worker · 154 calls per pass

| Placement | Run | Calls | Elapsed (s) | p95 queue (ms) | p95 decode (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU · one thread | 1 | 154 | 57.01 | 619 | 654 |
| CPU · one thread | 2 | 154 | 55.92 | 546 | 620 |
| CPU · four threads | 1 | 154 | 15.38 | 148 | 173 |
| CPU · four threads | 2 | 154 | 15.70 | 153 | 181 |
| GPU 3 | 1 | 154 | 1.97 | 11 | 74 |
| GPU 3 | 2 | 154 | 0.90 | 8 | 10 |

The CPU benefited from four threads.
The GPU cut both queue time and decode time further.
Its first pass was more than twice as long as its second, even after a one-clip warmup.
Both timings matter for a short workload.

### How the test held decoder input constant

Ten of the twelve original requests produced valid audio.
The test encoded each saved waveform once with SNAC and replayed those codes on each device.
The frame counts matched the original outputs.
The reconstructed codes can differ from the original generated codes.

The ten recordings ran as five consecutive pairs.
Each client submitted the next call as soon as the preceding one returned.
A single worker decoded the growing prefix every four frames with eight frames of lookahead, then decoded the final sequence.
SNAC and Vocos used FP32.

### What this changes for playback

The queue measured time from submission until the worker started.
Decode time included the return of samples to host memory.
The control excluded token generation, network transfer and playback.
It isolates decoder cost.
It cannot establish an audible start time or a stall-free service.

**Evidence**
[Intel run ledger](intel-runs.csv) · 15 December · intel-close-20261215-r1/codec1.jsonl, codec4.jsonl, codecxpu.jsonl and decoder.kernel.
Input audio from indic-tts-tp4-load-8TMc1N/stream, two clients.
Queue and decode p95 use nearest rank.

[Back to contents](#report-contents)

<a id="page-13"></a>

## 13 / ASR — Batching and service latency

**The fastest batch failed both repeats**

Across both clients, FP16 batch two reached a total of 40.82 audio seconds per wall second.
The next attempts stopped after 24 and 98 clips out of 200.
Batch one finished the same set three times and kept p95 response time at or below 1.82 seconds.

### Repeated tests on one warm B70 worker

| FP16 test | Batch | Done | Total audio s/s | p95 (s) | Word error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial sweep | 1 | 200/200 | 24.44 | 1.82 | 12.48% |
| Overnight | 1 | 200/200 | 25.47 | 1.77 | 12.48% |
| Confirmation | 1 | 200/200 | 25.41 | 1.81 | 12.48% |
| Overnight | 2 | 200/200 | 40.82 | 1.14 | 12.50% |
| Confirmation 1 | 2 | 24/200 | — | — | — |
| Confirmation 2 | 2 | 98/200 | — | — | — |

Indic-Transcribe-Core, PyTorch 2.15.0+xpu, two clients.
Batch one produced identical transcripts for all 200 clips across launches.
A dash excludes a partial run from speed and quality comparisons.
Both failed confirmations logged driver resets.

Single batch-two runs with BF16 and FP32 finished at 38.67 and 32.64 audio seconds per wall second.
FP16 and FP32 batch four stopped at 132 and 164 clips.
The fastest complete run overstates repeatable capacity.

### The service queue explains part of the delay

| FP32 batch 1 | Clients | p95 queue (s) | p95 service (s) | p95 total (s) | Over 2 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 1 | <0.001 | 1.23 | 1.23 | 0/200 |
| Repeat | 1 | <0.001 | 1.23 | 1.23 | 0/200 |
| Initial | 2 | 1.27 | 1.27 | 2.28 | 18/200 |
| Repeat | 2 | 1.24 | 1.24 | 2.32 | 17/200 |

Separate loopback service test.
The client timed each upload through receipt of the transcript.
Percentiles of queue and service times do not add to the percentile of total time.

For FP16 batch one, 57 of 72 labeled Hindi entities were correct.
Only 32 of 41 clips had every required entity correct.
These labels await review.
In a separate conversational Hindi test, 753/753 clips completed with 759 word edits in 13,641 reference words under the Monsoon scoring rules.

**Evidence**
Base folder results/intel-benchmark/ · b70-media-overnight-20261202/ASR/batch-one-repeats.md, results.md in its parent folder, served-asr-confirm-1ylo4c/ASR-MILESTONE.md and results/asr-quality-v1/ASR-QUALITY-RESULTS.md.

[Back to contents](#report-contents)

<a id="page-14"></a>

## 14 / ASR — Service reliability under repeat load

**Two of three isolated launches passed**

The same 200 clips produced identical transcripts in both completed trials.
A GPU reset interrupted the other trial.
A separate run alongside OCR finished all requests but missed the latency limit.

### A pass requires all requests and p95 at or below 2 seconds

| Test | GPU | Done | Total audio s/s | p95 (s) | Late | Failed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolated 1 | 1 | 200/200 | 24.13 | 1.883 | 6 | 0 |
| Isolated 2 | 1 | 164/200 | — | — | 7 | 36 |
| Isolated 3 | 2 | 200/200 | 23.92 | 1.935 | 8 | 0 |
| Alongside OCR | 1 | 200/200 | 23.37 | 2.006 | 11 | 0 |

Late counts successful responses over 2 s.
The failed launch had 34 HTTP 429 responses and two timeouts.
Its 1.989 s p95 excluded these failures.
Reporting that percentile alone would imply a pass.

Across the three isolated launches, 564 of 600 requests succeeded and 543 finished within 2 s.
All 564 transcripts matched the earlier output for the same clip.
Each completed 200-clip set had 560 word edits in 4,488 words and 936 character edits in 18,806 characters.

### The queue took about as long as transcription

| Completed trial | p95 queue (s) | p95 service (s) | Elapsed (s) |
| --- | ---: | ---: | ---: |
| Isolated 1 | 1.048 | 1.050 | 117.86 |
| Isolated 3 | 1.061 | 1.062 | 118.88 |
| Alongside OCR | 1.080 | 1.082 | 121.67 |

Two clients uploaded clips over local HTTP to a warm FP16 worker, one clip per batch.
Queue and service percentiles do not add to the total percentile.
The concurrent OCR job used separate cards.
A single observation cannot establish its effect.

### Longer run · GPU 3 reset on the second pass

The plan was three passes over 298 clips.
The worker completed 298 on the first pass and 271 on the second.
All 271 repeats matched.
Of 569 saved responses, 20 took over 2 s.
The reset ended the trial.
The 325 remaining slots have no recorded result.

Indic-Transcribe-Core e083ab7d, PyTorch 2.15.0+xpu.
Seed 0 shuffled the same 298 Hindi, Marathi and Kannada clips.
The shorter trials used the first 200.
Each launch checked a warmup against direct inference.

**Evidence**
[Intel run ledger](intel-runs.csv) · 15 December · intel-close-20261215-r1/asr1–asr5 and the media, solo, third and long kernel logs.
Transcript comparison with b70-media-overnight-20261202/ASR/trial-1/run.

[Back to contents](#report-contents)

<a id="page-15"></a>

## 15 / ASR — What GPU utilization can hide

**A busy GPU stopped returning transcripts**

GPU 1 reported almost 100% overall utilization after the reset.
Compute activity and memory bandwidth fell close to zero.
The client received 164 transcripts, 34 HTTP 429 errors and two timeouts.

### GPU 1 · Isolated run 2 · FP16, batch one, two clients

![Overall utilization averaged 99.96% after the reset, while compute utilization fell to 1.17% and memory bandwidth utilization to 0.10%.](figures/intel-reset.png)

| Window | Samples | GPU busy | Compute | Bandwidth | Power (W) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before reset | 100 | 91.80% | 91.80% | 10.75% | 115.2 |
| After reset | 59 | 99.96% | 1.17% | 0.10% | 99.2 |

The chart shows one-second samples.
The table gives arithmetic means on either side of the reset.
The two utilization traces use the same 0 to 100% scale.
Memory bandwidth and power use separate scales.

The GPU busy counter alone would suggest a full workload.
The compute counter, memory traffic and failed requests tell a different story.
The application must return a transcript for the request to count as successful.

**Evidence**
[Intel run ledger](intel-runs.csv) · 15 December · intel-close-20261215-r1/solo.csv, solo.kernel and asr3/summary.json.
The plot uses the exact timing window from the second isolated launch and the two XPU Manager utilization counters.

[Back to contents](#report-contents)

<a id="page-16"></a>

## 16 / ASR — Multilingual speech quality

**Speech errors varied widely by source**

The 11 December Bodhan test returned a transcript for all 500 clips across 23 language codes.
Word error ranged from 10.43% on Svarah to 35.01% on MUCS.
The pooled rate of 16.68% hides that difference.

### Five speech sources, weighted by reference words

| Source | Clips | Words | Word edits | Word error | Char. error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Svarah | 46 | 4,574 | 477 | 10.43% | 6.10% |
| Lahaja | 55 | 13,064 | 1,587 | 12.15% | 3.99% |
| DiarBench | 276 | 27,930 | 4,828 | 17.29% | 6.27% |
| FLEURS | 91 | 2,124 | 440 | 20.72% | 7.79% |
| MUCS | 32 | 3,410 | 1,194 | 35.01% | 33.51% |
| Pooled | 500 | 51,102 | 8,526 | 16.68% | 7.71% |

Word and character error rates divide total substitutions, insertions and deletions by reference length.
The speech scorer normalized Unicode, case, punctuation and whitespace.
Character counts retained spaces.
Lower error is better.

Indic-Transcribe-Core used FP16 and the supplied language for each clip.
The test included mixed-language speech.
DiarBench contributed 4,828 of 8,526 word edits.
The language breakdown on the next page explains where the errors occurred.
Sample size and language mix differ.

### Three languages in the transcription tests

| Language | Clips | Words | Word edits | Word error | Char. error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 133 | 19,187 | 2,888 | 15.05% | 7.90% |
| Marathi | 16 | 2,383 | 349 | 14.65% | 4.20% |
| Kannada | 16 | 350 | 105 | 30.00% | 8.92% |

These rows are subsets of the 500 clips and overlap the sources above.
The smaller Marathi and Kannada samples limit comparisons across languages.

The 11 December test used GPU 0, FP16 and the supplied language.
The decoder split long clips at pauses.
GPU 2 ran OCR at the same time.
The manifest and audio checksums matched.
The dataset README checksum differed.

**Evidence**
results/intel-benchmark/bodhan-eval-Yqw7ii · report.md, scores.csv and asr.jsonl.
Indic-Transcribe-Core revision e083ab7dfeeddcb5.
Speech dataset revision 02bce42859841fd8.

[Back to contents](#report-contents)

<a id="page-17"></a>

## 17 / ASR — Error patterns by language

**Bengali had the highest MUCS error rate**

The language with the higher error rate was different from the one with the most errors.
Hindi contributed 769 edits on MUCS because the reference contained more Hindi words.

### Which recordings account for the errors?

| Source and language | Clips | Words | Word edits | Word error |
| --- | ---: | ---: | ---: | ---: |
| DiarBench · Gujarati | 23 | 7,946 | 1,014 | 12.76% |
| DiarBench · Punjabi | 13 | 5,085 | 908 | 17.86% |
| MUCS · Hindi | 10 | 2,679 | 769 | 28.70% |
| MUCS · Bengali | 22 | 731 | 425 | 58.14% |

Bengali had the higher MUCS error rate.
Hindi contributed more edits because it supplied 79% of the words.
DiarBench Gujarati and Punjabi together accounted for 40% of that source’s word edits.
The sample mixes languages and recording conditions.

### How the denominator changes the interpretation

On DiarBench, Gujarati accounted for 21% of word edits and Punjabi for another 19%.
The Gujarati error rate was below the pooled DiarBench rate.
The larger number of reference words accounts for the high edit count.

| Source | Reference words | Word edits | Share of all edits |
| --- | ---: | ---: | ---: |
| DiarBench | 27,930 | 4,828 | 56.63% |
| MUCS | 3,410 | 1,194 | 14.00% |
| Other three sources | 19,762 | 2,504 | 29.37% |

### What the source labels can explain

The 500 clips cover 23 language codes, including mixed-language speech.
The evaluation supplied the language for each clip and mapped Konkani from gom to kok.
It did not measure automatic language selection.

The same normalized sources and edit counts underlie both tables.
Each word error rate divides pooled edits by pooled reference words.
The share of all edits uses 8,526 edits as the denominator.

**Evidence**
results/intel-benchmark/bodhan-eval-Yqw7ii · report.md, scores.csv and asr.jsonl.
Indic-Transcribe-Core revision e083ab7dfeeddcb5.
Speech dataset revision 02bce42859841fd8.

[Back to contents](#report-contents)

<a id="page-18"></a>

## 18 / Notes — Hardware and reliability

**Every GPU logged a reset on 15 December**

All four B70 cards logged a compute-engine timeout on 15 December.
The resets occurred during OCR, two transcription tests and Gemma tutoring.
The available logs do not identify the root cause.

### Resets affected several workloads on 2 December

| GPU | Selected affected trial | Completed / planned |
| ---: | --- | ---: |
| 0 | Gemma, two replicas at 512 clients | 124/512 |
| 0 | Transcription, FP16 batch two confirmation | 24/200 |
| 1 | Transcription, FP16 batch two confirmation | 98/200 |
| 2 | OCR, two workers with eight crops per batch | 11/20 |
| 3 | Speech synthesis, split devices with FP8 cache | 11/12 |

On 3 December, an initial Gemma launch failed to allocate memory.
A smaller allocation started, then lost the device during tutoring.
After the OMIX 0.5 change, a launch stalled and native synthesis reset.
These attempts produced no complete rate.

### Hardware and operating limits

The workstation has four 32 GB B70 cards, a Xeon 658X and about 60 GiB of host RAM.
Three cards use PCIe Gen5 ×16 and one uses ×8.
The trials changed software, card placement and workload.
They cannot establish a hardware ranking.

With long Gemma requests, an 8 GiB cache per card left at least 43.15 GiB of available host memory.
At 12 GiB, throughput rose only 4.1% and available memory fell as low as 0.23 GiB.

### 15 December · Driver events aligned with the workload

| UTC | GPU | Workload | Recorded outcome | Min. RAM (GiB) |
| --- | ---: | --- | --- | ---: |
| 08:11:30 | 0 | Bodhan OCR | 117/1,050 images | 37.06 |
| 08:17:13 | 1 | FP16 transcription | 164/200 clips | 53.62 |
| 08:27:02 | 2 | Two-user Gemma | 4/10 turns | 16.30 |
| 08:43:50 | 3 | Extended ASR | 569/894 planned | 53.50 |

Available host memory is the minimum in each monitoring window.
The first includes concurrent ASR.
The second covers both GPU 1 trials.
GPU 3 reported memory CAT errors during Gemma shutdown.
No host memory kill was logged in these windows.

Linux 7.2.6, Xe driver and GuC 70.72.1.
All four reset records contained IPEHR 0x61050001.
A common register value cannot identify a defective card or software component.

**Evidence**
b70-media-overnight-20261202/device-faults.md · intel-close-20261215-r1 · media, solo, long and tutor3 kernel logs, host memory and GPU samples.
The run ledger records incomplete tests separately.

[Back to contents](#report-contents)

<a id="page-19"></a>

## 19 / Notes — Conclusions and remaining evidence

**What the benchmarks establish**

The measurements support specific configuration choices.
The resets prevent a reliable capacity estimate for sustained service on this workstation.

### LLM · Peak batch output and tutoring are separate results

Four GPUs completed 512 fixed-length requests at 697.7 output tokens/s in total, with a 132.69 s p95 first-token wait.
The two-user tutoring result did not repeat.
A four-user replay and a review of normal-length tutoring answers remain unverified.

The earlier 2.7% graph difference came from repeated bursts on shared servers.
Fresh server comparisons remain open.
Host memory pressure began before the long-request load.
Its allocation source remains unknown.

### OCR · The output limit mattered more than paragraph splitting

The 512-token limit reduced pooled word error across 20 unseen pages.
At that setting, missed paragraph matches accounted for 97% of region character edits.
Coverage across the two Bodhan trials reached 199 distinct images of 1,050.
Full-set accuracy remains unknown.

### TTS · Decoder speed improved, but playback still failed

The GPU processed the same 154 decoder calls faster than the CPU.
That control excluded language-model generation.
The four-card service missed the playback target on all 192 attempts.
The transcription check covered every valid waveform.
It cannot measure listener preference.

### ASR · Short tests overstated sustained reliability

The two passing trials completed 400 clips at a combined client rate of 23.92 to 24.13 audio s/s per run.
The longer trial failed.
A successful repeat requires all 894 responses, p95 at or below 2 s and no reset.

The 15 December session ended after the fourth card reset.
The report excludes interrupted runs from throughput comparisons.
The results apply to the tested software, workload and host configuration.

**Evidence**
15 December · The [Intel run ledger](intel-runs.csv) lists scored samples and failed attempts.
The hardware plots use the [telemetry samples](intel-telemetry.csv).
No model, firmware or driver fix was tested.

[Back to contents](#report-contents)
