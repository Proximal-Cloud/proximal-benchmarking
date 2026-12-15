# Intel / Arc Pro B70 — inference benchmarks

Proximal · 15 December 2026 · 4 × 32 GB GPUs   /   Intel Xeon 658X

[Contents](#report-contents) · [Open PDF](intel-b70.pdf)

## Executive summary

Splitting Gemma across four GPUs raised throughput by 46% on the same 128 requests.
Allowing more text per crop reduced OCR errors in Hindi and Kannada.
GPU resets limited sustained service.

| Workload | Measured result | Service implications |
| --- | --- | --- |
| [LLM](#page-2) | Gemma 4 31B peaked at 697.7 output tokens/s in total across four GPUs. | At 512 clients, p95 time to first token was 132.69 s. This rate suits batch work. |
| [OCR](#page-8) | A 512-token limit cut word error by 10.16 percentage points in Hindi and 16.14 in Kannada. | The test used 20 unseen pages. Splitting paragraphs added no further gain. |
| [TTS](#page-10) | Buffered speech peaked at 2.47 audio seconds per second across eight users. | At that rate, p95 onset was 17.35 s. No request met both playback targets. |
| [ASR](#page-13) | Two clients reached 25.47 audio seconds per second at batch one, with 12.48% word error. | Five of six 200-clip trials passed without OCR. A longer run stopped at 569 of 894 clips. |

Total throughput covers all clients and GPUs in one run.
Per-stream speed excludes the wait for the first token.
The 95th percentile (p95) describes slower requests.

<a id="report-contents"></a>

## Contents

| Page | Section | Topic |
| ---: | --- | --- |
| [02](#page-2) | LLM · Large language models | [Batch throughput and response time](#page-2) |
| [03](#page-3) | LLM · Large language models | [Context length and memory](#page-3) |
| [04](#page-4) | LLM · Large language models | [GPU activity and scheduling](#page-4) |
| [05](#page-5) | LLM · Large language models | [Interactive tutoring](#page-5) |
| [06](#page-6) | LLM · Large language models | [GPU memory during tutoring](#page-6) |
| [07](#page-7) | OCR · Optical character recognition | [Decoding and page layout](#page-7) |
| [08](#page-8) | OCR · Optical character recognition | [Unseen pages and reading order](#page-8) |
| [09](#page-9) | OCR · Optical character recognition | [Multilingual page quality](#page-9) |
| [10](#page-10) | TTS · Text to speech | [Streaming and buffered playback](#page-10) |
| [11](#page-11) | TTS · Text to speech | [Playback gaps and speech content](#page-11) |
| [12](#page-12) | TTS · Text to speech | [Decoder placement and queue time](#page-12) |
| [13](#page-13) | ASR · Automatic speech recognition | [Transcription speed and reliability](#page-13) |
| [14](#page-14) | ASR · Automatic speech recognition | [What GPU utilization can hide](#page-14) |
| [15](#page-15) | ASR · Automatic speech recognition | [Multilingual speech quality](#page-15) |
| [16](#page-16) | Notes · Technical notes | [Hardware and service limits](#page-16) |
| [17](#page-17) | Notes · Technical notes | [XPU reset logs and device dumps](#page-17) |

Peak rates use completed workloads.
Interrupted trials count toward reliability.
See [page 16](#page-16) for service limits and [page 17](#page-17) for reset files.

<a id="page-2"></a>

## 02 / LLM — Batch throughput and response time

**Four GPUs raised throughput by 46% over two**

Gemma 4 31B produced 564.7 output tokens/s on four GPUs and 386.2 on two with the same 128 requests.
The highest total rate was 697.7 tokens/s at 512 clients.
The wait for the first token rose more than sixfold.

### One model across four cards completed every load

| Offered clients | Done | Total output tok/s | p95 first (s) | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 564.7 | 20.82 | 47.62 |
| 256 | 256 | 656.4 | 57.82 | 80.87 |
| 512 | 512 | 697.7 | 132.69 | 155.05 |

ShareGPT, one request per client, 16 warmups, seed 0 and temperature 0.
The test fixed the output length for each request.
Each load ran once.
Larger loads added prompts.
At 512 clients, 26 responses were empty or contained only spaces or line breaks.

### The layout of the model mattered at 128 clients

| Model layout | GPUs | Total output tok/s | p95 first (s) | p95 total (s) |
| --- | ---: | ---: | ---: | ---: |
| Tensor parallel | 2 | 386.2 | 27.71 | 69.25 |
| Two pipeline stages | 4 | 261.3 | 39.89 | 100.13 |
| Two copies | 4 | 372.6 | 52.46 | 64.39 |
| Tensor parallel | 4 | 564.7 | 20.82 | 47.62 |

Tensor parallelism splits each layer across the cards.
The four-card layout also reduced the p95 first-token wait by 6.89 s.
The comparison uses the faster of two complete two-card runs on the same server.

Each layout used 24 GiB of total cache except the two copies, which shared 12 GiB.
At higher loads the pipeline finished 186 of 256 requests and two copies finished 124 of 512.
These partial runs have no reported rate.

### What the peak measures

The burst counts generated tokens.
A separate chat check allowed normal stopping and returned 128 correct sums in 128 attempts.
That check covers arithmetic only.
Long prompts and interactive conversations put different demands on the same GPUs.

**Evidence**
Intel LLM Scaler 1.5 · Gemma 4 31B · INT4 weights, FP16 activations and cache, 4,096-token context, 64 sequences and 2,048 scheduler tokens.
Prefix caching and decode graphs enabled.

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

With FP8 cache on two cards, all 16 full-length requests decoded concurrently at both 16,384 and 32,768 tokens.
The respective p95 first-token waits were 50.3 minutes and 3.07 hours.
These runs establish that the sequences fit.
They do not qualify interactive use.

**Evidence**
Gemma 4 31B · ShareGPT token sequences · Four-card memory and latency measurements include the queue drain.
Host RAM and swap come from separate operating system counters.

[Back to contents](#report-contents)

<a id="page-4"></a>

## 04 / LLM — GPU activity and scheduling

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
Gemma 4 31B · Four B70s with 8 GiB of cache per card.
Each request used 8,192 input and 256 output tokens.
The chart aligns XPU Manager and vLLM samples with each load step.

[Back to contents](#report-contents)

<a id="page-5"></a>

## 05 / LLM — Interactive tutoring

**Two users saw faster responses than four**

At two users, Gemma 4 31B delivered a median of 19.5 tokens/s per stream.
Four users raised the total output rate but reduced the median stream rate to 14.1 tokens/s and doubled the first-token wait.

### Gemma 4 31B on two cards with conversation history

| Users | Turns | Total tok/s | Median tok/s per stream | p95 first (s) | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12 | 28.7 | 19.5 | 2.62 | 8.68 |
| 4 | 16 | 38.7 | 14.1 | 5.25 | 13.20 |

Total output includes both GPUs and all clients.
Each stream rate measures generation after the first token arrives.
The median covers completed turns.
The 60-second trials used a 4,096-token context and 128 output tokens per turn.

### Only the two-user configuration met both timing limits

The target required at least 95% of turns to start within 3 seconds and average at most 60 ms per subsequent token.
All 12 turns passed with two users.
None of the 16 passed with four.
The respective p95 times per output token were 57.4 and 82.8 ms.

The two-user result did not repeat on a different GPU pair.
A reset stopped the server 27.8 s into the measurement.
Four of ten turns finished and two met both limits.
The table excludes this partial run.

The completed tests used cards 0 and 2.
The interrupted test used cards 2 and 3.
Both pairs used the same Socratic workload with seed 7, 2,560 system tokens, 192 new input tokens per turn and history compaction at 3,328 tokens.

### A smaller model also reached a queue limit

| Clients | Done | Peak running | Peak KV use | Total output tok/s | p95 total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 32 | 16 | 91.07% | 161.54 | 37.15 |
| 24 | 40 | 17 | 96.79% | 160.82 | 53.12 |
| 32 | 48 | 17 | 96.79% | 164.36 | 62.01 |

Qwen3-4B BF16 on one B70, 8,192 input and 256 output tokens.
Its 147,776 cache slots held 17 simultaneous requests.
Moving from 16 to 32 clients added less than 2% throughput and raised p95 completion time by 67%.

**Evidence**
Gemma 4 31B · INT4 weights, BF16 activations and cache, 6 GiB of cache per card and eager execution.
Qwen used longer inputs and a different GPU count.
Compare rows within each table.

[Back to contents](#report-contents)

<a id="page-6"></a>

## 06 / LLM — GPU memory during tutoring

**Memory stayed allocated between compute bursts**

The two GPUs reserved memory as the server started.
Compute activity rose during warmup and tutoring.
Near the end of the trace, the driver reset GPU 2 and the service disconnected.

### Two-user tutoring from startup through shutdown

![On the two B70 cards, memory rose before sustained compute. GPU 2 reset about 167 seconds after capture began. Host memory fell and recovered on shutdown.](figures/intel-gemma.png)

Seconds from the first device sample.
The two upper traces show memory in use on each GPU.
Host RAM shows memory still available to the operating system.
All traces share one clock.

### Device memory and the token cache measure different things

GPU memory use peaked at 17.83 GiB on card 2 and 17.63 GiB on card 3.
It includes model weights, the reserved token cache and other allocations.
The server used at most 21.3% of its KV pool.

The server used at most two active request slots and one waiting slot.
Available host RAM stayed above 16 GiB.
The compute job timed out about 167 seconds into the capture.
These counters do not identify the cause.

**Evidence**
XPU Manager sampled device memory and compute activity about once per second.
The operating system reported available host RAM about every two seconds.
The vertical line marks the driver event.

[Back to contents](#report-contents)

<a id="page-7"></a>

## 07 / OCR — Decoding and page layout

**Correct word spacing reduced OCR errors**

> [!NOTE]
> **What changed**
> The default decoder sometimes printed symbols instead of spaces.
> Using the model’s own decoder restored spaces and fixed garbled characters without retraining.

On isolated blocks, word error fell from 99.46% to 7.55% in Hindi and from 99.49% to 16.70% in Kannada.
Both decoders processed full pages at 0.283 pages/s with one worker.

### The same model output with two decoders

| Sarvam blocks | Blocks | Processor WER | Checkpoint WER | Processor CER | Checkpoint CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 51 | 99.46% | 7.55% | 20.06% | 2.28% |
| Kannada | 51 | 99.49% | 16.70% | 18.81% | 5.26% |

WER and CER measure word and character error rates.
The processor’s default decoder and the decoder supplied with the model checkpoint received the same token IDs.
Each crop had a limit of 512 tokens.

### Two workers increased throughput and doubled the wait

| Workers | Crops per batch | Completed | Total pages/s | p95 page (s) | Region CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 40/40 | 0.283–0.290 | 5.92–6.02 | 47.48% |
| 2 | 4 | 20/20 | 0.364 | 11.69 | 47.51% |
| 2 | 8 | 11/20 | — | — | — |

Each run used the same 20 Nayana Natural pages, half Hindi and half Kannada, with the checkpoint decoder and a limit of 128 tokens per crop.
The one-worker row covers two complete runs.
A GPU reset interrupted the last configuration.

The detector matched 42 of 87 Hindi paragraphs and 33 of 56 Kannada paragraphs.
When the recognizer received the reference boxes directly, CER was 12.06% and 14.12%.
This control isolates recognition.
It excludes detection and reading order.

### Why recognizing a crop is easier than reading a page

A page reader must find each paragraph, recognize its text and put the paragraphs in order.
An isolated crop tests only recognition.
The page test counts missed reference characters as deletions in the region score.

Two changes can help with large paragraphs.
The recognizer can generate more tokens per crop, or the detector can split a box into smaller pieces.
The comparison on unseen documents tests both changes.

**Evidence**
IndicOCR · Sarvam text blocks and Nayana Natural pages.
The decoder comparison uses the same token IDs.
Page timing includes the detector, the recognizer and the conversion to text.

[Back to contents](#report-contents)

<a id="page-8"></a>

## 08 / OCR — Unseen pages and reading order

**A higher token limit reduced page errors**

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
NayanaOCRBench Natural 2684870a · IndicOCR cd50d301.
The test used 20 unseen documents and four settings per page.
The split rule uses gaps in the image and does not use the reference text.

[Back to contents](#report-contents)

<a id="page-9"></a>

## 09 / OCR — Multilingual page quality

**The multilingual sample covered 199 distinct pages**

IndicOCR returned text on 198 of 199 images.
Word error was 44.16% on printed pages and 26.48% on handwriting.
The two sets contain different documents and languages, so the rates describe each sample separately.

### Full-page scores count each image once

| Page type | Coverage | Languages | Words | Word edits | Word error | Char. error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Print | 166/500 | 22 | 35,159 | 15,527 | 44.16% | 39.91% |
| Handwriting | 33/550 | 11 | 1,265 | 335 | 26.48% | 9.41% |

Word and character error rates divide total edits by total reference length.
The printed references contained 219,092 characters and required 87,434 edits.
The handwriting references contained 8,886 characters and required 836 edits.

### How the samples fit together

The test selected three images per language in each set using the lowest file path hashes.
That gave 66 printed pages and 33 handwritten pages.
A wider test covered 117 printed pages, including 17 already scored.
The table keeps the original score for each repeated page and adds the 100 distinct pages.

A GPU reset interrupted the wider test before it reached handwriting.
One printed image produced no text and remains in the score.
The sample covers 33.2% of the printed pages and 6% of the handwritten pages.
It cannot establish accuracy on the full collection.

### What the page score measures

IndicOCR used the checkpoint tokenizer, BF16 recognition, eight crops per batch and 128 new tokens per crop.
The scorer compared full-page Markdown with the supplied reference after Unicode and whitespace normalization.
Punctuation, formatting and page order affect the score.

Handwriting references contain the text the writers were asked to copy.
The scorer excluded 44 PDFs compiled from the printed images.
The 512-token improvement measured on Nayana pages is specific to that dataset.

**Evidence**
Bodhan Indic OCR sample data 8e0908e3 · IndicOCR cd50d301.
The three-image sample used GPU 2.
The wider test used one worker per card on GPUs 0, 2 and 3.
Speech recognition ran on a separate card.

[Back to contents](#report-contents)

<a id="page-10"></a>

## 10 / TTS — Streaming and buffered playback

**Buffered speech reached 2.47 audio seconds per second**

At eight users, the fastest test produced 77.48 seconds of valid speech in 31.33 seconds.
Playback started too late for a live conversation.
Streaming started sooner, but every valid stream stalled.

### Best total rate at each load and quality across both trials

| Mode | Users | Valid / issued | Peak total audio s/s | p95 onset at peak (s) | Stalled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stream | 1 | 20/24 | 0.27 | 1.82 | 20/20 |
| Stream | 2 | 20/24 | 0.44 | 2.14 | 20/20 |
| Stream | 4 | 20/24 | 0.53 | 2.33 | 20/20 |
| Stream | 8 | 22/24 | 0.92 | 2.69 | 22/22 |
| Buffered | 1 | 20/24 | 0.30 | 12.41 | 0/20 |
| Buffered | 2 | 20/24 | 0.53 | 12.18 | 0/20 |
| Buffered | 4 | 20/24 | 0.85 | 12.92 | 0/20 |
| Buffered | 8 | 23/24 | 2.47 | 17.35 | 0/23 |

Peak rate and p95 audible onset come from the same trial.
Each trial used 12 prompts.
The total rate divides valid audio seconds across all users by elapsed time, including failed attempts.
Only valid outputs contribute to onset and stall counts.

### Why the fastest rate did not meet the playback target

Live playback required audible speech within 1.5 s and no stalls.
None of 192 attempts met both conditions.
Of 165 valid outputs, all 83 buffered recordings started late.
All 82 streams stalled, even when the simulated buffer doubled from 250 to 500 ms.

The fastest buffered test finished 12 of 12 prompts.
Its paired test finished 11 and delivered 1.06 audio seconds per second.
This variation limits what the peak can predict.

### What the hardware counters show

Indic-Speak ran across four B70s with FP16 and vLLM 0.35.0+xpu.
One CPU decoder generated 24 kHz audio.
The playback buffer held 250 ms.
Peak cache use stayed below 6.3% and host memory available stayed above 42 GiB.
Neither capture recorded a GPU reset or a host memory kill.

**Evidence**
Indic-Speak 76e0814 · Four B70s with one CPU waveform decoder.
Each load used six Hindi prompts, five English prompts and one Kannada prompt.
The same prompts and seeds were used in both modes.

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
Indic-Speak · The playback calculation uses sample counts and chunk arrival times.
Indic-Transcribe-Core scored all 165 valid recordings against their input text.
The generation limit was 2,520 tokens.

[Back to contents](#report-contents)

<a id="page-12"></a>

## 12 / TTS — Decoder placement and queue time

**GPU placement cut waveform decoding time**

One GPU completed 154 decoder calls from two clients in as little as 0.90 s.
The fastest four-thread CPU pass took 15.38 s.
The test isolates a source of delay in the delivery path.

### One decoder worker · 154 calls per pass

| Decoder | Calls per pass | Elapsed (s) | p95 queue (ms) | p95 decode (ms) |
| --- | ---: | ---: | ---: | ---: |
| CPU · one thread | 154 | 55.92–57.01 | 546–619 | 620–654 |
| CPU · four threads | 154 | 15.38–15.70 | 148–153 | 173–181 |
| GPU 3 | 154 | 0.90–1.97 | 8–11 | 10–74 |

Each range covers two passes.
The GPU cut both queue and decode time, even in its slower pass.
Both measurements exclude language model generation.
The client submitted the next call as soon as the decoder returned the previous result.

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

The queue measured time until a worker started.
Decode time included the return of audio to host memory.
A separate live test used a dedicated GPU decoder with two users.
It reached 1.61 audio seconds per second, but every valid stream stalled.
Faster decoding alone did not ensure uninterrupted speech.

**Evidence**
SNAC and Vocos · FP32.
The control used 10 valid recordings from the two-user streaming trial.
The separate live test completed 11 of 12 prompts in each trial and logged one GPU reset.

[Back to contents](#report-contents)

<a id="page-13"></a>

## 13 / ASR — Transcription speed and reliability

**Batch one met the target in five of six trials**

One B70 transcribed 23.92 to 25.47 seconds of speech per second across two clients in five complete FP16 trials.
Processing two clips at once raised the peak to 40.82, but both repeat attempts failed.

### Two clients on one card with the same 200 clips

| Precision | Batch | Passed / tried | Best total audio s/s | p95 at best (s) | Word error |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 1 | 5/6 | 25.47 | 1.77 | 12.48% |
| FP16 | 2 | 1/3 | 40.82 | 1.14 | 12.50% |
| BF16 | 2 | 1/1 | 38.67 | 1.21 | 12.52% |
| FP32 | 2 | 1/1 | 32.64 | 1.45 | 12.48% |

A pass required 200 responses and a p95 completion time of at most 2 s.
Rate, latency and error in each row come from the same completed trial.
The comparison excludes the separate test with concurrent OCR.
Single trials cannot establish repeatability.

The five complete batch-one runs returned identical transcripts.
The failed run returned 164 of 200.
At batch two, the two failed FP16 attempts stopped at 24 and 98 clips.
The table counts interrupted trials in the denominator and excludes them from peak rates.

### How queue time affected the two-second target

| FP16 batch one | Completed | p95 queue (s) | p95 service (s) | p95 total (s) | Late |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU 1 | 200/200 | 1.048 | 1.050 | 1.883 | 6 |
| GPU 2 | 200/200 | 1.061 | 1.062 | 1.935 | 8 |
| GPU 1 with OCR | 200/200 | 1.080 | 1.082 | 2.006 | 11 |

These three complete runs recorded separate queue and service timing.
The OCR workload ran on other cards.
The latency percentiles do not add.
Late counts responses over two seconds.

### Sustained load exposed a reliability limit

A longer batch-one trial covered all 298 clips once.
The worker returned 271 identical repeats before GPU 3 reset.
Of 569 saved responses, 20 were late.
The remaining 325 of 894 planned requests have no recorded result.

**Evidence**
Indic-Transcribe-Core e083ab7d · PyTorch 2.15.0+xpu · Hindi, Marathi and Kannada.
Seed 0 shuffled 298 clips.
Short tests used the first 200.
Local HTTP timing included upload, queue, inference and response.

[Back to contents](#report-contents)

<a id="page-14"></a>

## 14 / ASR — What GPU utilization can hide

**A busy GPU stopped returning transcripts**

GPU 1 reported almost 100% overall utilization after the reset.
Compute activity and memory bandwidth fell close to zero.
The client received 164 transcripts, 34 HTTP 429 errors and two timeouts.

### GPU 1 · Two clients, FP16 and one clip per batch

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
XPU Manager and Xe driver events · Samples cover the 200-request test that returned 164 transcripts.
Time starts with the first measured request.
The vertical line marks the compute engine reset.

[Back to contents](#report-contents)

<a id="page-15"></a>

## 15 / ASR — Multilingual speech quality

**Speech recognition returned all 500 transcripts**

Indic-Transcribe-Core achieved 16.68% word error across 23 language codes in the Bodhan evaluation.
Error rates ranged from 10.43% on Svarah to 35.01% on MUCS.
The pooled score depends on the mix of recordings.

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

DiarBench accounted for 56.63% of all word edits.
Gujarati and Punjabi contributed 1,922 of its 4,828 edits.
MUCS had the highest rate.
Within MUCS, Bengali had 58.14% word error and Hindi had 28.70%.
Hindi contributed more edits because it contained more words.

### Three languages shared with the latency workload

| Language | Clips | Words | Word edits | Word error | Char. error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 133 | 19,187 | 2,888 | 15.05% | 7.90% |
| Marathi | 16 | 2,383 | 349 | 14.65% | 4.20% |
| Kannada | 16 | 350 | 105 | 30.00% | 8.92% |

These language rows are subsets of the 500 recordings.
The timing tests used a different collection.
The smaller Marathi and Kannada samples limit comparisons across languages.

### How recognition quality was measured

The model received the reference language for each clip, including mixed-language recordings.
The decoder split long audio at pauses.
Scoring normalized Unicode, case, punctuation and whitespace.
The evaluation did not test automatic language selection.

**Evidence**
Bodhan ASR evaluation 02bce428 · Indic-Transcribe-Core e083ab7d, FP16 on GPU 0 with OCR on GPU 2.
Audio and manifest checksums matched.
The dataset README checksum differed.

[Back to contents](#report-contents)

<a id="page-16"></a>

## 16 / Notes — Hardware and service limits

**Resets occurred at different compute loads**

Compute reached 99.99% before two of four resets.
GPU memory use was at most 55.9% in the last samples.
In the long-prompt test on page 4, four GPUs averaged 99.62% compute and finished all 64 requests without a reset.

[Open the reset logs and device dump locations](#page-17)

### Where the driver interrupted work

| GPU | Workload | Done / total | GPU memory, GiB (%) | GPU busy | Compute | Host GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | OCR | 117/1,050 | 5.82 (18.2%) | 99.99% | 99.99% | 37.06 |
| 1 | ASR | 164/200 | 3.50 (11.0%) | 87.07% | 87.07% | 53.62 |
| 2 | Gemma | 4/10 | 17.83 (55.9%) | 99.99% | 99.99% | 16.30 |
| 3 | Extended ASR | 569/894 | 3.58 (11.2%) | 93.53% | 93.53% | 53.50 |

The last sample on each affected card came 0.40 to 0.75 s before the reset.
GPU memory shows the amount and share used out of 31.89 GiB per card.
Host GiB shows the minimum available system RAM during each capture.
Totals count pages, clips or tutoring turns.

### Ten seconds before each reset and five seconds after

![Four separate resets. Before each event the overall and compute lines closely overlap. On every card the second sample after reset showed 99.99% overall GPU use and 0% compute.](figures/intel-windows.png)

Each heading gives the mean compute utilization over the ten samples before the reset.
The lines overlap when the counters agree.
Each panel shows a separate event.

In the second sample after each reset, GPU busy and copy activity both read 99.99%.
Compute read 0% and memory bandwidth use was below 0.06%.
The driver logged compute timeouts without a host memory kill.
These samples do not establish that high utilization caused the resets.

### How the measurements were collected

```bash
xpu-smi dump --device=-1 --metrics ALL --interval 1 --date --format=csv,nounits
```

XPU Manager sampled all four GPUs once per second.
We matched PCI addresses and UTC times to Xe logs.
GPU busy (utilization.gpu) measures the busiest engine’s active time.
The other fields are utilization.compute, utilization.copy, memory.used and memory.total.

**Evidence**
Intel Xeon 658X, 60 GiB RAM, four 32 GB B70s (PCIe Gen5, three ×16 and one ×8).
Linux 7.2.6 with Xe and GuC 70.72.1.
The [Intel run ledger](intel-runs.csv) contains trial results.
The hardware plots use the [telemetry samples](intel-telemetry.csv).

[Back to contents](#report-contents)

<a id="page-17"></a>

## 17 / Notes — XPU reset logs and device dumps

**Xe compute engine resets on all four B70s**

On intel-proximal, the Xe driver logged a compute engine reset and a timed-out job in each case on page 16.
The kernel logs and GPU samples remain available.
We found no saved device dumps for those four events.

### 15 December 2026  /  Files for the four resets on page 16

```text
/root/proximal-benchmarking/results/intel-close-20261215-r1/
```

| GPU | Workload | Reset time (UTC) | PCI address | Xe log | XPU samples |
| --- | --- | --- | --- | --- | --- |
| 0 | OCR | 08:11:30.397645 | 0000:0d:00.0 | media.kernel | media.csv |
| 1 | ASR | 08:17:13.634641 | 0000:64:00.0 | solo.kernel | solo.csv |
| 2 | Gemma | 08:27:02.558646 | 0000:90:00.0 | tutor3.kernel | tutor3.csv |
| 3 | Extended ASR | 08:43:50.711814 | 0000:a6:00.0 | long.kernel | long.csv |

In each log, find “Engine reset” and “Timedout job” for engine_class=ccs.
The driver reported a temporary dump at /sys/class/drm/cardN/device/devcoredump/data.
GPU 0 used card1, GPU 1 used card2, GPU 2 used card3 and GPU 3 used card4.
Those dumps are no longer available.

### How to check the ASR failure on GPU 1

Open solo.kernel at line 15 and filter solo.csv to DeviceId 1.
At 08:17:15.333 UTC, the copy engine reported 99.99% activity, compute reported 0% and memory bandwidth use was 0.04%.
The run returned 164 of 200 transcripts.
See asr3/summary.json for the request counts and page 14 for the chart.

### Saved Xe device dumps from separate runs

```text
/root/proximal-benchmarking/results/
```

| GPU | Workload | Reset (UTC, 2026) | Dump path relative to the directory above |
| --- | --- | --- | --- |
| 0 | ASR | 23 Nov 15:16:03 | intel-asr.krPWqF/card1-xe.txt.gz |
| 1 | Qwen3 4B | 10 Dec 11:57:43 | xpu-telemetry-XlRsCg/card2-xe.txt.gz |
| 2 | Gemma 31B | 27 Nov 11:49:41 | gemma-context-ydBzOn/4096/xe-card3.dump.gz |
| 2 | Indic-Speak | 04 Dec 13:14:14 | tts-alt-DrMlSQ/TTS/card2/xe-coredump.gz |
| 3 | Gemma 31B | 23 Nov 14:44:46 | intel-scaler-recheck-alt.GWCwfM/card4-xe.txt.gz |

Each dump has a matching log in the same directory.
Use kernel-errors.log for GPU 0, kernel-utc.log for GPU 1, kernel.log for both GPU 2 cases and kernel-window.log for GPU 3.

### Recommended files for the Intel ticket

```text
/root/proximal-benchmarking/results/xpu-telemetry-XlRsCg/
```

Use card2-xe.txt.gz, kernel-utc.log and xpu.csv together.
All three cover the Qwen3 reset on GPU 1.
An authorized operator on intel-proximal can retrieve the files.

**Evidence**
Verified on intel-proximal, 15 December 2026 · Linux 7.2.6-070206-generic, Xe, GuC 70.72.1.
Each compressed dump passed gzip validation.
Its process ID, job sequence number and GuC ID matched the kernel log.

[Back to contents](#report-contents)
