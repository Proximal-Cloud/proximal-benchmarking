# Intel / Arc Pro B70 — inference benchmarks

Proximal · 15 December 2026 · November – 11 December 2026

[All reports](README.md) · [Standalone PDF](intel-b70.pdf) · [Combined PDF](benchmark-index.pdf)

<a id="contents"></a>

## Executive summary

One B70 served two transcription clients across three launches.
All three runs returned the same transcripts for all 200 clips.
Both repeats with larger batches failed.

| Workload | Measured result | Recommended action |
| --- | --- | --- |
| [LLM](#page-4) | Two users met the tutoring target. At four, the p95 first-token wait rose to 5.25 s. | Keep two users for the next trial. Use the four-card burst results for offline work. |
| [OCR](#page-5) | One worker completed 20 pages twice. Region character error was 47.48%. | Check region detection on new pages before increasing the worker count. |
| [TTS](#page-7) | Of 192 attempts, 165 produced valid audio. None met both playback targets. | Defer live playback. Check the decoder and gaps between chunks. |
| [ASR](#page-8) | Batch one processed 24.44–25.47 audio s/s in total. The p95 stayed at or below 1.82 s. | Extend the two-client trial on one GPU and monitor driver resets. |

Total throughput covers all clients and GPUs in one run.
Per-stream speed excludes the wait for the first token.
The 95th percentile (p95) describes slower requests.

## Contents

| Page | Section | Topic |
| ---: | --- | --- |
| [02](#page-2) | LLM · Large language models | [Short requests and peak throughput](#page-2) |
| [03](#page-3) | LLM · Large language models | [Context length and memory](#page-3) |
| [04](#page-4) | LLM · Large language models | [Tutoring and request queues](#page-4) |
| [05](#page-5) | OCR · Optical character recognition | [Decoding and page layout](#page-5) |
| [06](#page-6) | OCR · Optical character recognition | [Multilingual page quality](#page-6) |
| [07](#page-7) | TTS · Text to speech | [Streaming and buffered playback](#page-7) |
| [08](#page-8) | ASR · Automatic speech recognition | [Batching and service latency](#page-8) |
| [09](#page-9) | ASR · Automatic speech recognition | [Multilingual speech quality](#page-9) |
| [10](#page-10) | Notes · Technical notes | [Hardware and reliability](#page-10) |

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
Review actual tutoring answers before using burst speed to plan a service.

On two cards, FP16 cache delivered 369.3 and 386.2 tokens/s versus 55.3 and 57.3 with FP8 cache at 128 clients.
Both passed the addition check.
Selective decode graphs averaged 2.7% above eager FP16 across two trials each.
That small gain needs independent repeats.

**Evidence**
Base folder results/intel-benchmark/ · gemma-four-b70-20261202/results.md and tp4/load-\*.json, gemma-tuning-IWGuns/results.md and all-gemma-stats.md.
The layout comparison ran on Intel LLM Scaler.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-3"></a>

## 03 / LLM — Context length and memory

**8 GiB per card preserved host memory**

With 8 GiB of key-value (KV) cache per GPU, the four GPUs together delivered 85.87 output tokens/s across 64 long requests.
Reserving 12 GiB raised the rate to 89.37, but peak swap use rose from 0.16 to 9.34 GiB.
Use 8 GiB for the next run on this host.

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
Allocation tracing is needed to explain the host memory drop.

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
Base folder results/intel-benchmark/ · all-gemma-stats.md, gemma-tp4-kv12-2048-UGK2EO/kv-comparison.csv, gemma-tp4-kv8-1024-9jVawO/step-summary.csv and gemma-context16-FariPj.
A dash indicates no swap sample.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-4"></a>

## 04 / LLM — Tutoring and request queues

**Two tutoring users met the first-token target**

Gemma produced more tokens in total at four users, but the median speed per stream fell from 19.5 to 14.1 tokens/s.
In a separate Qwen test, at most 17 requests ran at the same time.

### Gemma tutoring slowed per stream as total output rose

| Users | Turns | Total tok/s | Median tok/s per stream | p95 first (s) | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12 | 28.7 | 19.5 | 2.62 | 8.68 |
| 4 | 16 | 38.7 | 14.1 | 5.25 | 13.20 |

Totals cover both GPUs and all users.
Each stream rate counts output tokens per second after the first token arrives.
The median covers completed turns.
Gemma used a 4K limit, 128 output tokens per turn and BF16 cache.
Only the two-user run met the 3 s first-token target.

The Gemma client kept conversation history and generated 128 tokens per turn.
Warmup, measurement and drain each had a 60 s limit.
First-token latency includes time spent waiting to start.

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

### What the queue means for users

Increasing the Qwen load from 16 to 32 clients raised total throughput by less than 2%.
The p95 completion time grew from 37.15 to 62.01 seconds.
The cache limited the number of requests that could run together.

Qwen3-4B and Gemma 4 31B used different prompts, response lengths and GPU counts.
Use the rows within each test to assess how additional clients affected response time.

**Evidence**
results/intel-benchmark · gemma-context-ydBzOn/4096/socratic-2.json, 4096-ramp/socratic-4.json, all-gemma-stats.md and qwen-step-load-1duV5X/combined-steps.csv.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-5"></a>

## 05 / OCR — Decoding and page layout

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
Test it on unseen pages with a longer generation limit.
On the three changed Hindi pages alone, raising the limit from 128 to 512 cut unsplit word error from 71.17% to 26.02%.

**Evidence**
Base folder results/intel-benchmark/ · indic-ocr-WI4Y9n/DECODER-LAYOUT.md, paragraph-pilot/PARAGRAPH-BOUNDARIES.md in that folder and b70-media-overnight-20261202/results.md.
The overnight incomplete trial issued 12 pages.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-6"></a>

## 06 / OCR — Multilingual page quality

**All 99 pages returned text, with frequent errors**

The Bodhan pilot found a word error rate of 26.48% on handwritten pages and 47.81% on printed pages.
The two samples cover different languages and page types.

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

### Full-page scoring includes layout errors

| Page set | Reference words | Word edits | Reference characters | Character edits |
| --- | ---: | ---: | ---: | ---: |
| Handwriting | 1,265 | 335 | 8,886 | 836 |
| Print | 13,952 | 6,670 | 87,591 | 37,101 |

The scorer compared full-page Markdown with reference text after normalizing Unicode and whitespace.
The region tests on the previous page matched individual text boxes.
Those scores measure a different task.

### How to use the sample

The samples cover 6% of handwritten pages and 13.2% of printed pages.
Evaluate the rest before comparing the difficulty of the two sets.
Keep these quality scores separate from the timing tests on other inputs.

IndicOCR used the checkpoint tokenizer, batches of eight crops and a limit of 128 new tokens per crop.
The test ran on GPU 2 while speech recognition ran on GPU 0.
No page returned empty text.

For a repeat, keep the same page identifiers and score the full page alongside the detected regions.
Review missing content and reading order separately.

**Evidence**
results/intel-benchmark/bodhan-eval-Yqw7ii · report.md, scores.csv and ocr.jsonl.
IndicOCR revision cd50d301d0e17e8e.
Page dataset revision 8e0908e305650cb9.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-7"></a>

## 07 / TTS — Streaming and buffered playback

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

### What to test next

Measure intervals between audio chunks and time spent waiting for the CPU decoder.
Repeat the same Hindi, English and Kannada prompts with controlled decoder placement.
Keep late and incomplete requests in the denominator.
Add listening or transcription checks before claiming intelligibility.

**Evidence**
Base folder results/intel-benchmark/ · tts-tp4-waveform.md, indic-tts-tp4-load-8TMc1N/all-levels.csv, indic-tts-repeat-V8TPWn/comparison.csv and report.md.
Earlier split-device trials appear in b70-media-overnight-20261202/results.md.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-8"></a>

## 08 / ASR — Batching and service latency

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
Preserve the failed attempts when estimating reliability.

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

[Back to contents](#contents) · [All reports](README.md)

<a id="page-9"></a>

## 09 / ASR — Multilingual speech quality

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
Inspect that source for the largest absolute reduction and MUCS for the highest error rate.
Sample size and language mix differ.

### Three languages in the transcription benchmarks

| Language | Clips | Words | Word edits | Word error | Char. error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 133 | 19,187 | 2,888 | 15.05% | 7.90% |
| Marathi | 16 | 2,383 | 349 | 14.65% | 4.20% |
| Kannada | 16 | 350 | 105 | 30.00% | 8.92% |

These language rows are a subset of the 500 clips above.
Hindi accounts for 133 clips.
The Marathi and Kannada samples have 16 each.
Use larger samples before drawing conclusions about language coverage.

The 11 December evaluation used GPU 0 and the checkpoint decoder that splits long audio at pauses.
It supplied the reference language for each clip.
A separate OCR job ran on GPU 2.

All listed audio and manifest checksums matched.
The dataset README checksum differed.
The report uses pooled edits recalculated from the saved per-item records.

**Evidence**
results/intel-benchmark/bodhan-eval-Yqw7ii · report.md, scores.csv and asr.jsonl.
Indic-Transcribe-Core revision e083ab7dfeeddcb5.
Speech dataset revision 02bce42859841fd8.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-10"></a>

## 10 / Notes — Hardware and reliability

**Later tests completed after resets on all four GPUs**

Driver logs showed resets on all four GPUs on 2 December.
On 10 December, one of these cards finished all 215 fixed-length Qwen requests across two runs.
Earlier tutoring tests had reset on the same card during the same boot.
The cause remains unresolved.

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

### Next validation steps

Start with three independent launches of the two-client transcription baseline.
Then replay Gemma tutoring at two and four users with the same history.

Change one setting per trial.
Save request timing, queue depth, host memory, GPU counters and driver events on the same clock.
Report each repeat separately.
Use the highest load that repeatedly meets completion, latency and quality targets for planning.

**Evidence**
results/intel-benchmark · b70-media-overnight-20261202/device-faults.md, qwen-step-load-1duV5X/summary.md and all-gemma-stats.md.
See also results/benchmark-context-20261203/appendices/December-3-evidence.md.

[Back to contents](#contents) · [All reports](README.md)
