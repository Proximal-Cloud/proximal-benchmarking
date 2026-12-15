# C-DAC Airawat / NVIDIA A100 — inference benchmarks

Proximal · 15 December 2026 · 28 October – 15 December 2026   /   cn14

[All reports](README.md) · [Standalone PDF](cdac-a100.pdf) · [Combined PDF](benchmark-index.pdf)

<a id="contents"></a>

## Executive summary

One A100 transcribed every clip within two seconds at 16 clients in two trials.
At 20 clients, 40 of 200 requests exceeded the limit.

| Workload | Measured result | Recommended action |
| --- | --- | --- |
| [LLM](#page-3) | Two users met both limits on all 24 tutoring turns across two single-GPU trials. | Check what the tutor remembers after it replaces the history with a summary. |
| [OCR](#page-5) | Both 128-token runs finished all 20 pages in time. Character error remained at 49.10%. | Inspect long paragraphs for missing text before using the shorter limit. |
| [TTS](#page-7) | At four clients, 22 of 24 prompts met the playback target across two servers. | Investigate the two generation failures before increasing the load. |
| [ASR](#page-8) | At 16 clients, one GPU processed speech at 176× real time in total. The p95 was 1.53–1.58 s. | Run a longer trial with BF16 weights, batches of eight and more Kannada clips. |

Total throughput covers all clients and GPUs in one run.
Per-stream speed excludes the wait for the first token.
The 95th percentile (p95) describes slower requests.

## Contents

| Page | Section | Topic |
| ---: | --- | --- |
| [02](#page-2) | LLM · Large language models | [Short requests and peak throughput](#page-2) |
| [03](#page-3) | LLM · Large language models | [Tutoring and conversation history](#page-3) |
| [04](#page-4) | LLM · Large language models | [Gemma configuration](#page-4) |
| [05](#page-5) | OCR · Optical character recognition | [Page speed and text accuracy](#page-5) |
| [06](#page-6) | TTS · Text to speech | [Generation and stream speed](#page-6) |
| [07](#page-7) | TTS · Text to speech | [Playback and reliability](#page-7) |
| [08](#page-8) | ASR · Automatic speech recognition | [Concurrent transcription](#page-8) |
| [09](#page-9) | ASR · Automatic speech recognition | [Historical replay and scoring](#page-9) |
| [10](#page-10) | Notes · Technical notes | [Hardware and reproducibility](#page-10) |

The [run ledger](cdac-runs.csv) covers 96 measured loads and quality samples.
Tests on separate GPUs shared the same host.

<a id="page-2"></a>

## 02 / LLM — Short requests and peak throughput

**Two GPUs reached 970 tokens/s with longer waits**

Across 32 clients, two GPUs generated 788.4 output tokens/s in total and an estimated 393 of 400 requests met both timing limits.
At 64 clients, throughput reached 969.8 but the p95 wait for the first token rose from 0.73 to 3.63 seconds.

### Fixed workload, different numbers of clients

| Profile | Clients | Done | Total output tok/s | p95 first (s) | p95/token (ms) | In time¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nov | 16 | 400 | 453.3 | 0.62 | 42.4 | — |
| B | 16 | 400 | 450.2 | 0.62 | 41.9 | 396 |
| C | 16 | 400 | 452.8 | 0.51 | 42.1 | 396 |
| C | 32 | 400 | 625.3 | 0.95 | 65.9 | 368 |
| D | 32 | 400 | 788.4 | 0.73 | 49.5 | 393 |
| C | 64 | 400 | 628.2 | 9.82 | 187.3 | 30 |
| D | 64 | 400 | 969.8 | 3.63 | 111.2 | 246 |

Nov and B used one card at a 40,960-token limit.
C used one and D used two at 16,384 tokens.
Each row used 86,569 input and 92,892 output tokens from ShareGPT V3.
B reproduced the November rate within 0.7%.
At 32 clients, D added 26% throughput over C.

¹ In time means a first token within 3 s and at most 60 ms per subsequent output token on average.
vLLM omitted total times for individual requests.
We summed token intervals to estimate timing and checked p95 against the client.
The 32-client run on D included 19 blank responses.
November lacks per-request timing.

### Higher burst rates came with longer waits

| Server | Clients | Done | Total output tok/s | p95 first (s) | p95 total (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 32 | 32 | 317.7 | 3.82 | 23.10 |
| B | 32 | 32 | 316.3 | 3.44 | 23.15 |
| A | 64 | 64 | 484.3 | 4.71 | 27.00 |
| B | 64 | 64 | 478.5 | 4.47 | 27.34 |
| A | 128 | 128 | 517.2 | 36.73 | 50.15 |
| B | 128 | 128 | 500.1 | 39.62 | 51.62 |
| B | 256 | 256 | 557.3 | 83.33 | 97.42 |

One request per client after warmup.
Larger bursts add prompts.
A second 32-client burst on A reached 335.5 tokens/s in total.
Repeated prompts may reuse cached prefixes.
These short bursts do not measure steady service.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · 5 November public_gemma31b-w4_sharegpt and 15 December wide16, sustained16/32/64, pair32/64, g32/64/128, repeat32 and wide32/64/128/256.
See the Gemma configuration table for profiles A–D.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-3"></a>

## 03 / LLM — Tutoring and conversation history

**Two tutoring users met the target on one GPU**

Two users met both timing targets on all 24 turns across two single-card runs.
At four users, two cards improved the result to 24 of 28 turns, or 86%.
That fell short of the 95% requirement.

### The two limits must hold on the same turn

| Profile | Users | In time / sent | Total tok/s | Median tok/s per stream | First (s) | ms/token | End-to-end (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 2 | 12/12 | 70.8 | 38.7 | 2.80 | 26.5 | 28.07 |
| B | 4 | 5/20 | 116.8 | 33.9 | 5.44 | 32.1 | 33.76 |
| C | 2 | 12/12 | 71.5 | 38.9 | 2.79 | 26.4 | 27.84 |
| C | 4 | 9/20 | 118.6 | 33.4 | 4.73 | 32.1 | 33.59 |
| D | 4 | 24/28 | 168.4 | 46.6 | 3.27 | 22.7 | 23.94 |
| D | 8 | 20/45 | 264.7 | 36.6 | 3.53 | 29.5 | 30.87 |

Total output covers all users on the listed GPUs.
The stream column shows the median output tokens per second across completed turns, excluding the wait for the first token.
Latency columns show p95.
The target requires at least 95% of turns to meet both 3 s to first token and 60 ms per output token, with fewer than 1% errors.
B and C used one card.
D split the model between two.
All December turns completed without request errors.

### History length changes the work per turn

| 5 November | Turns | Mean input tokens | Total tok/s | Median tok/s per stream | p95 first (s) | p95 total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 users | 18 | 22,428 | 61.7 | 34.4 | 5.40 | 39.84 |
| 4 users | 10 | 24,590 | 40.1 | 14.4 | 39.86 | 109.39 |
| 8 users | 14 | 22,554 | 47.7 | 11.9 | 104.11 | 194.49 |
| 16 users | 5 | 20,531 | 44.4 | 10.2 | 269.49 | 368.19 |

Both versions generated synthetic classroom text with a common 12,000-token instruction.
Each turn added about 1,000 input tokens and forced 1,000 output tokens.
Temperature was 0.7 with no pause between turns.
The prompt generator used seed 7 plus the user count.

In October, the two-user run took 5.41 s to first token at p95.
November gave 5.40 s.
Both used a 32,000-token history threshold and 1,500 summary tokens.
The December tests used a 14,800-token threshold and an 800-token summary.
Each measured December turn used a simulated summary.
About 12,032 of 13,889 prompt tokens came from cache.
The tests did not score retention of earlier information.

November used 300 s per load.
December used 180 s after two warmup turns per user.
The initial client returned “unrecognized arguments: --summary-tokens 800”.
The run copy enabled the existing summary setting as a command option.

Before adopting shorter summaries, check how much of the earlier conversation the tutor retains.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · 5 November socratic_gemma31b-w4 and 15 December wide-tutor, short-tutor, dual-tutor.
Rates count output in each timed window.
Turn counts use requests started in the window, including those finished during drain.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-4"></a>

## 04 / LLM — Gemma configuration

**How the four Gemma profiles differ**

The December tests used the text component of Gemma 4 31B IT with the same model revision and tokenizer.
Match the profile letter in each results table to the settings below.

### vLLM 0.23.0 server profiles

| Profile | GPU IDs | TP | Context | Scheduler tokens | KV tokens | Test |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Nov | 0 | 1 | 40,960 | 2,496 | 117,762 | Archive |
| A | 0 | 1 | 16,384 | 1,024 | 84,256 | Burst |
| B | 0 | 1 | 40,960 | 2,496 | 101,979 | Replay and bursts |
| C | 2 | 1 | 16,384 | 1,024 | 97,865 | Single GPU |
| D | 0 + 1 | 2 | 16,384 | 1,024 | 300,590 | Two GPUs |

TP is the number of tensor-parallel ranks.
Context is the per-sequence token limit.
The scheduler limits tokens processed in one step.
KV tokens describe engine cache capacity.
The November server and B used the same main limits, with different cache allocations.

Gemma used quantization-aware training with symmetric INT4 weights in groups of 32 and BF16 activations.
The Marlin kernel read compressed tensors.
The automatic key and value cache used BF16.
The text model had 60 layers, width 5,376, 32 attention heads, 16 key and value heads and a 1,024-token sliding window.

The December servers used 64 sequences, 92% GPU memory, prefix caching, chunked prefill and CUDA graphs.
D spanned two CPU sockets.
The first run stalled in warmup with zero tokens.
The log reported “No available shared memory broadcast block found in 60 seconds”.
The retry disabled custom all-reduce and direct GPU peer transfers.

### How to interpret the short-request test

The vLLM client used the OpenAI completions endpoint, ShareGPT V3 cleaned split, prompts up to 1,024 tokens, seed 0 and temperature 0.
It warmed up with 16 requests and sent requests up to the client limit with no rate limit.
It ignored early stops to match the reference output lengths.

At 16 clients on B, 18 of 400 outputs contained only whitespace or were empty.
At 32 on D the count was 19.
On C, 32 simultaneous addition questions with normal stopping returned 32 exact answers.
The chat client used seed 0, temperature 0 and a 64-token limit.
This small check cannot establish tutoring quality.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · Server startup records for gemma-server, wide-server, final-server and pair-server.
The archive contains the November startup log.
KV capacities come from runtime logs and can vary at launch.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-5"></a>

## 05 / OCR — Page speed and text accuracy

**The p95 page time fell 77% with a shorter limit**

At 128 output tokens per crop, all 20 pages finished within 15 seconds on two separate runs.
The p95 fell from 33.45 to 7.58 seconds on the same card.
The character error rate remained high at 49.10%.

### One pass over the same 20 pages

| GPU | Decoder | Workers | Limit | Total pages/s | p95 (s) | In 15 s | Char. error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | Processor | 1 | 2,048 | 0.099 | 33.45 | 16 | 124.69% |
| 2 | Checkpoint | 1 | 2,048 | 0.097 | 34.17 | 16 | 124.69% |
| 2 | Checkpoint | 2 | 2,048 | 0.120 | 53.42 | 15 | 124.69% |
| 2 | Checkpoint | 1 | 512 | 0.156 | 10.86 | 20 | 59.32% |
| 2 | Checkpoint | 1 | 256 | 0.169 | 9.70 | 20 | 50.04% |
| 2 | Checkpoint | 1 | 128 | 0.224 | 7.58 | 20 | 49.10% |
| 1 | Checkpoint | 1 | 128 | 0.242 | 6.93 | 20 | 49.10% |

IndicOCR used FP32 layout settings, BF16 recognition weights and batches of eight crops.
The limit is the maximum generated tokens per crop.
All seven runs returned 20 pages.
The second 128-token run used GPU 1.

Recognition took 197.7 seconds in the default run.
Layout took 3.5 seconds.
Changing only the decoder kept the error count unchanged.
Limiting generation reduced both processing time and extra text on this sample.

### Fifty-three text regions had no close match

The English sample contained six book pages, five colorful textbook pages and nine exam pages.
The scorer matched 132 of 185 reference paragraphs to predicted boxes.
The remaining 53 accounted for 6,161 missing characters.

The scorer paired boxes once, starting with the highest intersection over union and requiring at least 0.50.
It normalized Unicode and whitespace and counted missed text as deletions.
Insertions can push the error rate above 100%.
The default run had 46,301 edits in 37,132 reference characters.
The 128-token runs had 18,232 each.

This metric excludes extra unmatched boxes, tables and page order.
Check truncation on long paragraphs before adopting the cap.
In November, eight workers reused pages, completed 196 of 200 and took 215.60 s at p95.
That run tested a different load.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · 15 December ocr-default, ocr8, cap512, cap256, cap128 and read128.
5 November ocr.
The score uses bench/ocr_workload.py and the OmniDocBench annotations matched to the image hashes.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-6"></a>

## 06 / TTS — Generation and stream speed

**Token throughput overstates playback capacity**

Across 16 clients, the speech model produced enough tokens for 22.11 seconds of estimated audio per second in total.
The test stopped before waveform decoding.
The next page measures sound delivery and stalls.

### One complete waveform at a time

| Trial | GPU | Items | Audio (s) | Wall (s) | Single-stream speed | p95 total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 28 Oct | 2 | 36 | 391.3 | 368.2 | 1.063× | 29.20 |
| 5 Nov | 2 | 36 | 391.3 | 366.7 | 1.067× | 28.90 |
| 15 Dec | 2 | 36 | 391.3 | 364.2 | 1.075× | 28.83 |

The Hugging Face client generated the same 391.3 s of audio in each trial.
Even the fastest run fell short of the 1.2× speed target.
The complete pipeline used Indic-Speak, SNAC and Vocos to produce 24 kHz audio.

### Parallel generation without waveform decoding

| Trial | Clients | Requests | Est. total audio s/s | p5 per stream | Hit length cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 Nov | 1 | 25 | 1.78 | 1.77× | 12.00% |
| 5 Nov | 4 | 83 | 6.33 | 1.57× | 12.05% |
| 5 Nov | 8 | 166 | 12.18 | 1.50× | 10.84% |
| 5 Nov | 16 | 321 | 22.29 | 1.36× | 8.72% |
| 5 Nov | 32 | 497 | 37.79 | 1.16× | 11.67% |
| 5 Nov | 64 | 834 | 61.23 | 0.92× | 11.15% |
| 15 Dec | 16 | 295 | 22.11 | 1.36× | 11.53% |

The client divided token counts by 82.03 tokens per second of audio.
The total combines every client.
The fifth percentile (p5) describes individual streams at the slow end of the distribution.
In November it fell below 1.2× at 32 clients.
At 64 clients even the high aggregate rate hid streams slower than playback.

The December token test ran for 120 s after 20 s of warmup.
Both December modes used temperature 0.6, top-p 0.9, top-k 50 and a 2,520-token limit.
The native test used three passes over 12 tutoring prompts with seeds 1000 plus the prompt and pass indices.
Six prompts carry Hindi labels, five English and one Kannada.
The Hindi set includes mixed-language text.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · tts_hf and tts_vllm from 28 October and 5 November.
native and lm16 from 15 December.
The default prompts are in bench/tts_texts.py.
The 1.2× speed target comes from config/spec.yaml.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-7"></a>

## 07 / TTS — Playback and reliability

**The playback result varied across servers**

Four clients received usable audio for all 12 prompts in the first half-second buffer trial.
A fresh server delivered 10 of 12 at both four and eight clients.
Four requests hit the length limit.
This test did not score pronunciation.

### How often could a listener start on time?

| Flush / buffer | Clients | Sent | Valid | Usable | Stalls | p95 start (s) | Total audio s/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 4 | 12 | 10 | 0 | 0 | 5.11 | 2.66 |
| 4 / 0.25 s | 1 | 12 | 11 | 11 | 0 | 0.69 | 1.12 |
| 4 / 0.25 s | 2 | 12 | 11 | 11 | 0 | 0.85 | 1.97 |
| 4 / 0.25 s | 2 | 12 | 11 | 11 | 0 | 0.86 | 1.97 |
| 4 / 0.25 s | 4 | 8 | 7 | 7 | 0 | 0.84 | 4.64 |
| 4 / 0.25 s | 8 | 12 | 10 | 10 | 0 | 0.95 | 2.10 |
| 8 / 0.50 s | 4 | 12 | 12 | 12 | 0 | 1.05 | 5.64 |
| 8 / 0.50 s | 4 | 12 | 10 | 10 | 0 | 1.05 | 2.01 |
| 8 / 0.50 s | 8 | 12 | 10 | 10 | 0 | 1.20 | 2.58 |

Usable means valid audio, an audible start within 1.5 s and no playback stalls.
The client detected sound at the first 20 ms frame at or above −40 dBFS.
Total audio s/s counts valid audio from all clients per elapsed second.
The bottom two rows used a fresh server.

### A precision check found an error that speed alone missed

With default CUDA settings, the client stopped all four streaming trials early.
Of 48 planned requests, 15 started.
Thirteen failed with “streamed samples differ from full decoding by more than one PCM16 step”.
Two hit the length limit.
Waiting for full decoding delayed playback.

We turned off TF32 in the FP32 decoder for all streaming rows above.
One four-client run still failed the sample check and stopped at eight requests.
Other failed requests reached the token limit.
We then changed two settings together, from four to eight frames per flush and from 0.25 to 0.50 s of buffer.
Lookahead stayed at eight frames.

The vLLM tests used Indic-Speak 3B on GPU 1 with BF16 weights and cache, 4,096 context tokens, 64 sequences and 75% memory in December.
November used GPU 2 and 85% memory.
vLLM used temperature 0.6, top-p 0.9, top-k 50 and a 2,520-token cap.
Playback seeds started at 1000.
SNAC and Vocos ran on the same GPU.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · 15 December stream1/2/4/8, buffered4, exact1/2/4/8, repeat2, larger4 and buffercheck4/8.
One pass includes 12 prompts.
Times are relative to scheduled request starts and cover valid audio only.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-8"></a>

## 08 / ASR — Concurrent transcription

**Sixteen clients met the two-second limit twice**

At batch size eight, one A100 processed 2,844 seconds of speech in about 16 seconds.
At 16 clients, the slowest clip in each run took less than two seconds.
At 20 clients, one clip in five took longer.

### At four clients, BF16 processed more audio than FP16

| Weights | Batch cap | Clients | Total audio s/s | p95 (s) | Late | Word error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 2 | 38.4 | 1.36 | 0 | 12.43% |
| FP16 | 4 | 4 | 68.5 | 1.32 | 0 | 12.50% |
| BF16 | 4 | 4 | 108.9 | 0.90 | 0 | 12.54% |
| BF16 | 4 | 4 | 105.8 | 0.95 | 0 | 12.54% |
| BF16 | 8 | 8 | 151.3 | 1.07 | 0 | 12.52% |
| BF16 | 8 | 8 | 177.0 | 0.94 | 0 | 12.52% |
| BF16 | 8 | 12 | 143.8 | 1.47 | 0 | 12.54% |
| BF16 | 8 | 16 | 176.4 | 1.58 | 0 | 12.52% |
| BF16 | 8 | 16 | 176.1 | 1.53 | 0 | 12.52% |
| BF16 | 8 | 20 | 164.3 | 2.16 | 40 | 12.52% |
| BF16 | 8 | 24 | 123.5 | 4.17 | 176 | 12.54% |

A warm Hugging Face server on GPU 1 waited up to 5 ms to form each batch.
The client measured upload, queue, inference and response on the same host.
All requests completed.
We applied the single-clip 2 s target to each request at load.

### Word error ranged from 10% to 18% by language

| Language | Clips | Word edits | Words | Word error | Character error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 102 | 292 | 2,862 | 10.20% | 4.47% |
| Marathi | 65 | 183 | 1,155 | 15.84% | 6.04% |
| Kannada | 33 | 87 | 471 | 18.47% | 4.84% |
| Pooled | 200 | 562 | 4,488 | 12.52% | 4.96% |

The manifest combined ReadNet and FLEURS.
Of 300 original recordings, 298 qualified as labeled mono 16 kHz PCM16 clips up to 30 s.
A shuffle with seed 0 selected 137 ReadNet and 63 FLEURS clips.
Both 16-client runs had the same edit counts.

Across eight clients, the total rate varied from 151 to 177 audio seconds per second.
Use 16 as a tested limit for this short workload.
Validate with longer traffic and more Kannada speech before reserving capacity.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · 15 December served-bfloat16, served-float16, confirm4, confirm8, extra8 and boundary.
The rows use 200 distinct clips each.
The language breakdown uses the second 16-client trial.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-9"></a>

## 09 / ASR — Historical replay and scoring

**The speech replay came within 0.5% of November**

The 15 December replay processed 8,835 seconds of speech in 174.4 seconds.
Its 50.67× rate was within 0.5% of 5 November.
The reported word error changed when the client changed which 30 utterances it scored.

### Batch one on the same 406 joined utterances

| Trial | GPU | Audio (s) | Wall (s) | Single stream (audio s/s) | p95 sample (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 28 Oct | 2 | 8,835 | 169.9 | 52.00 | 1.15 |
| 5 Nov | 2 | 8,835 | 173.7 | 50.87 | 1.19 |
| 15 Dec | 1 | 8,835 | 174.4 | 50.67 | 1.24 |

The December replay used Indic-Transcribe-Core with the Hugging Face CUDA loader and BF16 weights.
Throughput covers the entire set.
Latency and text quality cover 30 utterances.
The archive matches the first 30 Hindi utterances.
The last date used a seeded shuffle.

ReadNet supplied 100 Hindi and 100 Marathi recordings.
The FLEURS test split supplied 50 each in Hindi and Kannada.
The client used each language list twice, joined clips with 0.4 seconds of silence and targeted 20 seconds per utterance.
Audio duration includes reuse and silence.

### The choice of clips affects the error rate

| Trial | Sample | p95 (s) | Word error | Character error |
| --- | --- | ---: | ---: | ---: |
| 28 Oct | First 30 | 1.15 | 10.78% | 5.26% |
| 5 Nov | First 30 | 1.19 | 10.78% | 5.26% |
| 15 Dec | Shuffle | 1.24 | 13.29% | 6.18% |
| 15 Dec replay | First 30 | 1.13 | 10.78% | 5.26% |
| 15 Dec replay | Shuffle | 0.74 | 13.29% | 6.18% |

The shuffle used seed 0 and selected 17 Hindi, nine Marathi and four Kannada utterances.
The scorer normalized Unicode and case, removed punctuation and excluded spaces from character counts.
It divided total edits by reference length.

This replay measures local calls on joined audio.
The service tests on the preceding page timed individual uploads, queue delay and responses.
The two rates answer different questions.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · asr.json from 28 October and 5 November, asr-full.json and matched.json from 15 December.
Input hashes matched the saved November utterances.
The older test fixture rounded the recording duration.

[Back to contents](#contents) · [All reports](README.md)

<a id="page-10"></a>

## 10 / Notes — Hardware and reproducibility

**Three A100 cards shared one host**

On Airawat node cn14, tests could run at the same time on separate GPUs.
Each rate applies to one deployment.
Only profile D used two cards.
The measurements do not establish a combined rate for the node.

### Hardware and software on 15 December

| Component | Recorded configuration |
| --- | --- |
| Host | Xeon Gold 6538Y+, 1 TiB RAM, Ubuntu 24.04.4 LTS |
| GPU | 3 × A100 PCIe, 40,960 MiB each, MIG off, driver 595.71.05 |
| Runtime | Python 3.12, PyTorch 2.11.0+cu130, Transformers 5.12.1 |
| Text and speech servers | vLLM 0.23.0, CUDA graphs, one or two ranks |
| GPU 0 | Gemma A, B and one rank of D |
| GPU 1 | Transcription, speech, OCR repeat and one rank of D |
| GPU 2 | OCR, native synthesis and the final Gemma tests |

### Model and dataset versions

| Checkpoint or input | Revision or file digest prefix |
| --- | --- |
| google/gemma-4-31B-it-qat-w4a16-ct | 52f3f65bc7a02d55 |
| bodhan-ai/indic-transcribe-core | e083ab7dfeeddcb5 |
| bodhan-ai/indic-speak | 76e0814f189321ef |
| hubertsiuzdak/snac_24khz | d73ad176a12188fc |
| bodhan-ai/indic-ocr | cd50d301d0e17e8e |
| OmniDocBench reference snapshot | aa1ee96d106dbe53 |
| ShareGPT V3 unfiltered cleaned split | SHA-256 35f0e213ce091ed9 |
| Shared ReadNet and FLEURS manifest | SHA-256 55c210eac5953d9e |

Before the run, the home audio cache lacked one file.
The shared copy contained all 300.
The 406 joined files matched the November files byte for byte.
The ShareGPT copies and all 20 page images also matched between caches.

Use the date and source column in the ledger to locate a run.
A blank cell means the measure does not apply or was unavailable.
Setup attempts produced no measured rates.
No input recordings, pages or transcripts are included.

**Evidence**
[C-DAC run ledger](cdac-runs.csv) · Run directory cdac-20261215-r1.
Code from 18fcab1, with a local summary length option.
The archive uses the October results folder and cdac-20261105-1458.
Revision prefixes identify the cached checkpoints.

[Back to contents](#contents) · [All reports](README.md)
