# C-DAC Airawat / NVIDIA A100 — inference benchmarks

Proximal · 16 December 2026 · Airawat   /   cn14   /   3 × A100 PCIe

[Contents](#report-contents) · [Open PDF](cdac-a100.pdf) · [Tuning ledger](data/cdac-tuning.csv) · [Reproduction guide](reproduction.md) · [Glossary](../../reference/glossary.md)

<a id="report-contents"></a>

## Executive summary

With one A100 per service, cn14 ran 13 tutoring clients, four OCR workers and 44 transcription clients at once.
All three met their p95 targets.
Speech synthesis remained less reliable.

| Workload | Measured result | What limits the result |
| --- | --- | --- |
| [LLM](#page-3) | Two GPUs served 24 short sessions at 388–391 tokens/s total and 18.2 per stream. | Long prompts changed capacity. Five clients passed twice and six passed once. |
| [OCR](#page-6) | Four workers completed all 80 page requests on time at 0.689 pages/s on one A100. | On 1,050 Bodhan pages, offline character error fell from 34.01% to 20.38%. Handwriting error rose. |
| [TTS](#page-8) | One A100 delivered 16.07 audio s/s in total at 16 clients. One of 48 clips started late. | A fresh server met every playback limit on only 36 of 48 planned requests. |
| [ASR](#page-10) | One A100 processed 438–448 audio s/s for 44 clients. All 3,576 uploads took at most 2 s. | With other services active, 132 of 6,854 were late. Bodhan word error was 16.69% with native decoding. |

Total throughput covers all clients and GPUs in one run.
Per-stream speed excludes the wait for the first token.
The 95th percentile (p95) describes slower requests.

## Contents

| Page | Section | Topic |
| ---: | --- | --- |
| [02](#page-2) | LLM · Large language models | [Short requests and peak throughput](#page-2) |
| [03](#page-3) | LLM · Large language models | [Tutoring and conversation history](#page-3) |
| [04](#page-4) | LLM · Large language models | [Gemma configuration and cache](#page-4) |
| [05](#page-5) | LLM · Large language models | [Speculation and quantization](#page-5) |
| [06](#page-6) | OCR · Optical character recognition | [Page speed and text accuracy](#page-6) |
| [07](#page-7) | OCR · Optical character recognition | [Bodhan page evaluation](#page-7) |
| [08](#page-8) | TTS · Text to speech | [Playback under load](#page-8) |
| [09](#page-9) | TTS · Text to speech | [Separate decoding and intelligibility](#page-9) |
| [10](#page-10) | ASR · Automatic speech recognition | [Concurrent transcription](#page-10) |
| [11](#page-11) | ASR · Automatic speech recognition | [Precision, batching and error rates](#page-11) |
| [12](#page-12) | ASR · Automatic speech recognition | [Bodhan speech evaluation](#page-12) |
| [13](#page-13) | Notes · Technical notes | [Three services on one node](#page-13) |
| [14](#page-14) | Notes · Technical notes | [Hardware and reproducibility](#page-14) |

See the [tuning ledger](data/cdac-tuning.csv) for the new trials and the [run ledger](data/cdac-runs.csv) for 96 earlier observations.
The same host ran all tests.

<a id="page-2"></a>

## 02 / LLM — Short requests and peak throughput

**More output can mean a longer wait**

> [!NOTE]
> **What changed**
> Tensor parallelism splits the model across two GPUs.
> Both cards work on every response.
> They must exchange intermediate results before they can continue.

On the same 400 ShareGPT requests, both pairs delivered about 789 tokens/s at 32 clients.
At 40 clients, Pair B reached 840 tokens/s but missed the limit of 60 ms per output token.

### ShareGPT V3  /  400 requests per row

| Server | Clients | Done | Total tok/s | First (s) | ms/token | In time | Blank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 16 | 400 | 452.8 | 0.51 | 42.1 | 396 | 19 |
| Single | 32 | 400 | 625.3 | 0.95 | 65.9 | 368 | 21 |
| Pair A | 32 | 400 | 788.4 | 0.73 | 49.5 | 393 | 19 |
| Single | 64 | 400 | 628.2 | 9.82 | 187.3 | 30 | 20 |
| Pair A | 64 | 400 | 969.8 | 3.63 | 111.2 | 246 | 19 |
| Pair B | 32 | 400 | 789.6 | 1.03 | 50.5 | 391 | 16 |
| Pair B | 40 | 400 | 840.3 | 1.53 | 63.3 | 372 | 18 |

Both timing columns show p95.
In time counts requests with a first token in 3 s or less and at most 60 ms per subsequent token on average.
We estimated the second measure from recorded token intervals.
A blank response still counts as complete in a speed test.

### What the client asked the model to do

The client sent prompts of up to 1,024 tokens with no rate limit.
It used the cleaned ShareGPT split, seed 0, temperature 0 and 16 warmup requests.
It suppressed early stops to match the reference lengths.
The reference load contained 86,569 input and 92,892 output tokens.

### What a serving team can use

Use 32 clients as the best tested two-card load for this timing target.
At 64, Pair A reached 969.8 tokens/s but only 246 of 400 requests met both limits.
Check answer quality under normal stopping before sizing a service.

Single used GPU 2.
Pair A used GPUs 0 and 1.
Pair B used GPUs 1 and 2.
The configuration table on page 4 gives the scheduler limits.
These results describe the complete server.

**Evidence**
[C-DAC run ledger](data/cdac-runs.csv) · sustained16/32/64 and pair32/64.
[Tuning ledger](data/cdac-tuning.csv) · dual-chat.
The fixed-length client timed completions.

[Back to contents](#report-contents)

<a id="page-3"></a>

## 03 / LLM — Tutoring and conversation history

**Two GPUs sustained 24 short conversations**

> [!NOTE]
> **What changed**
> A smaller scheduling step limits how many prompt tokens the server processes at once.
> Shorter steps let it return to active students sooner.
> We also reduced the maximum number of active sequences.

Both trials at 24 clients met both limits on all 688 turns.
Total throughput stayed between 388 and 391 tokens/s.
The median stream delivered 18.2 tokens/s after the first token.

### Short exchanges  /  2,560 system, 192 new and 128 output tokens

| Profile | Clients | In time | Total tok/s | Per stream | First (s) | ms/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 12 | 94/96 | 220.2 | 23.8 | 2.65 | 50.4 |
| Tuned | 13 | 260/260 | 229.5 | 21.6 | 1.38 | 52.2 |
| Tuned | 14 | 93/98 | 220.6 | 18.9 | 1.68 | 59.3 |
| Pair B | 24 | 202/202 | 390.6 | 18.2 | 1.44 | 57.7 |
| Pair B | 28 | 19/196 | 387.7 | 14.8 | 1.63 | 69.3 |
| Pair repeat | 24 | 486/486 | 388.4 | 18.2 | 0.94 | 57.9 |
| Pair B | 26 | 251/286 | 394.3 | 17.0 | 1.27 | 61.9 |
| Mixed | 13 | 559/559 | 241.9 | 22.1 | 1.66 | 51.4 |

Mixed used a 4,096-token history threshold on one GPU with OCR and ASR on other cards.
Per stream is median output tokens/s after the first token.
Times show p95.
Counts include turns started in the window that finished later.

### Long exchanges  /  12,000 system, 1,000 new and 1,000 output tokens

| Profile | Clients | In time | Total tok/s | Per stream | First (s) | ms/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single | 2 | 6/6 | 71.6 | 39.1 | 2.77 | 26.3 |
| Single | 3 | 5/9 | 96.2 | 36.3 | 4.08 | 29.0 |
| Pair B | 4 | 16/16 | 170.0 | 46.5 | 2.12 | 22.4 |
| Pair B | 5 | 20/20 | 183.8 | 40.2 | 2.13 | 25.8 |
| Pair repeat | 5 | 25/25 | 187.5 | 41.0 | 2.35 | 25.5 |
| Pair B | 6 | 18/18 | 215.8 | 38.6 | 2.36 | 27.0 |

Six clients passed once.
Five passed twice.
The client replaced earlier messages with simulated summaries.
This test does not score recall.

At least 95% of turns must meet both the 3 s first-token limit and 60 ms per token.
Both p95 limits must hold with fewer than 1% errors and zero preemptions.
At 14 clients, 93 of 98 is only 94.9%.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · l0s, lt-s, ls1-s, dual-s, dual-repeat, dual-edge, mix-tutor, l0h, dual-h and dual-long.

[Back to contents](#report-contents)

<a id="page-4"></a>

## 04 / LLM — Gemma configuration and cache

**The request queue grew before memory filled**

> [!NOTE]
> **What changed**
> The key and value cache stores earlier attention calculations.
> Reuse saves work.
> Each active conversation still needs GPU time for its next token.

At 20 clients the original server used 83% of its cache at peak.
Just 11 of 100 turns met both limits.
At 28 clients the cache reached 99.6% and vLLM interrupted work eight times.

![With 64 server slots, the peak queue grew from 7 to 23 requests. At 28 and 36 clients, no turn met both time limits.](figures/cdac-llm-queue.png)

At 26 clients on Pair B, GPU busy time averaged 99.8% while the cache peaked at only 28.1%.
The p95 time per token rose to 61.9 ms.
Free cache alone could not guarantee fast delivery.

### Gemma 4 31B IT  /  text only, 16,384 tokens per sequence

| Server | GPU IDs | Ranks | Slots | Tokens per step | KV cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 0 or 2 | 1 | 64 | 1,024 | BF16 |
| Tuned | 0 | 1 | 32 | 512 | BF16 |
| Pair A | 0 + 1 | 2 | 64 | 1,024 | BF16 |
| Pair B | 1 + 2 | 2 | 48 | 512 | BF16 |

Quantization-aware training produced 4-bit weights in groups of 32.
Marlin reads the packed weights.
Activations use BF16.
vLLM 0.23.0 used 92% memory, prefix caching, chunked prefill and CUDA graphs.
Each pair disabled custom all-reduce and NCCL peer transfers after a stalled startup.

### How the client simulated a longer lesson

The short profile replaced history at 3,328 tokens with a 256-token summary.
At 12 clients a 4,096-token threshold gave 234.7 tokens/s.
At 5,632 the cache hit rate fell from 88% to 59% and only 4 of 48 turns passed.
The long profile used 14,800 and 800 tokens.

The client used synthetic text, temperature 0.7, forced output length, no user pause and one warmup turn per client.
The ledger lists the final prompt seed, including the client count.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · l0s, ls1-s, ls1c4096, ls1c5632, lsp-s, dual-edge.
[C-DAC run ledger](data/cdac-runs.csv) · sustained and pair.
Queue and cache peaks come from vLLM counters.
The cache measure is distinct from GPU memory use.

[Back to contents](#report-contents)

<a id="page-5"></a>

## 05 / LLM — Speculation and quantization

**Faster starts came with slower streams**

> [!NOTE]
> **What changed**
> Speculative decoding looks for repeated words in the prompt.
> It proposes several tokens at once.
> The main model checks each proposal and discards guesses that do not match.

The model accepted 1,537 of 3,346 proposed tokens.
At 12 clients, the p95 first token arrived 0.46 s sooner.
Median stream speed fell from 22.9 to 19.4 tokens/s.
The standard setting delivered more tokens overall.

### One GPU  /  32 slots and 512 scheduler tokens

| Profile | Clients | In time | Total tok/s | Per stream | First (s) | ms/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 12 | 96/96 | 224.9 | 22.9 | 1.60 | 51.3 |
| Speculative | 12 | 107/108 | 220.4 | 19.4 | 1.14 | 57.7 |
| History 4k | 12 | 120/120 | 234.7 | 23.4 | 1.66 | 48.7 |
| History 5.5k | 12 | 4/48 | 101.4 | 10.5 | 7.27 | 110.6 |
| Repeat | 12 | 252/252 | 221.3 | 22.7 | 1.37 | 49.8 |
| Repeat | 13 | 260/260 | 229.5 | 21.6 | 1.38 | 52.2 |
| 4k repeat | 12 | 276/276 | 232.1 | 22.9 | 1.63 | 48.9 |
| 4k repeat | 13 | 286/286 | 242.1 | 22.1 | 1.66 | 51.4 |

The history thresholds were 3,328, 4,096 and 5,632 tokens.
Prompt lookup matched two to five tokens.
The first four windows lasted 60, 65, 70 and 70 s.
Repeats used seed 11 plus clients and at least 150 s.
At 13 clients, the 4,096-token threshold raised output from 229 to 242 tokens/s.

### Why we retained the BF16 cache

| Cache | Outcome | Observed result |
| --- | --- | --- |
| BF16 | Served | 98,912 cache tokens on the tuned server |
| FP8 E4M3 | Startup failed | Triton rejected fp8e4nv on this architecture |
| FP8 E5M2 | Startup failed | vLLM rejected this cache and checkpoint pairing |

Cache precision and weight precision are independent.
We kept the same W4A16 model for both cache attempts.
Neither produced a speed or quality measurement.

The tuned, speculative and paired servers each answered 32 of 32 addition questions exactly with normal stopping.
We used temperature 0, seed 0 and a 64-token cap.
This narrow check does not score explanations or teaching quality.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · ls1-s, lsp-s, ls1c4096, ls1c5632, lt-s and lt4k.
Speculative metrics are counter differences for the load and its warmup.
Startup logs lk8 and le5 have no timing results.

[Back to contents](#report-contents)

<a id="page-6"></a>

## 06 / OCR — Page speed and text accuracy

**More workers raised page throughput**

> [!NOTE]
> **What changed**
> A worker locates text, groups the cropped regions and reads them together.
> Flash Linear Attention (FLA) and a fast causal convolution kernel accelerate part of the recognition model.

At two workers and 16 crops per batch, the optimized kernels raised the total from 0.431 to 0.542 pages/s.
Four workers sustained 0.689 pages/s over 80 requests.
Neither five nor six workers improved the rate.

| Kernels | Workers | Crops | Cap | Pages/s | p95 (s) | In 15 s | Char. error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 1 | 8 | 128 | 0.240 | 7.42 | 20/20 | 49.10% |
| Original | 2 | 16 | 128 | 0.431 | 8.93 | 20/20 | 49.05% |
| FLA | 2 | 16 | 128 | 0.497 | 7.41 | 20/20 | 49.11% |
| FLA + conv | 2 | 16 | 128 | 0.542 | 6.53 | 20/20 | 49.10% |
| FLA + conv | 3 | 16 | 128 | 0.635 | 7.33 | 20/20 | 49.10% |
| FLA + conv | 4 | 16 | 128 | 0.678 | 10.35 | 20/20 | 49.10% |
| FLA + conv | 4 | 16 | 160 | 0.584 | 12.42 | 20/20 | 47.86% |
| FLA + conv | 4 | 16 | 128 | 0.689 | 10.16 | 80/80 | 49.10% |
| FLA + conv | 5 | 16 | 128 | 0.666 | 12.49 | 40/40 | 49.10% |
| FLA + conv | 6 | 16 | 128 | 0.658 | 14.60 | 39/40 | 49.10% |
| FLA + conv | 4 | 16 | 160 | 0.596 | 12.26 | 160/160 | 47.86% |

Each pass reused the same 20 English OmniDocBench pages.
Pages/s covers one A100.
FLA alone used the original convolution.
The combined path used FLA 0.6.1 and causal-conv1d 1.7.0.
Layout used FP32 and text recognition used BF16.

### The 160-token limit reduced character error

![Four workers read the most pages at 128 tokens. The fewest character edits occurred at 160.](figures/cdac-ocr-cap.png)

At 160 tokens, the model made 17,772 edits in 37,132 characters.
With one original worker, error rose to 60.69% at 64 tokens and 124.69% at 2,048.
Extra text counts as insertions.

The scorer paired 132 of 185 paragraphs at a minimum 50% overlap.
It counted 6,161 missing characters in the other 53 regions as deletions.
Extra unpaired boxes, tables and reading order fall outside this score.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · o128, ob16w2, of16w2, oc16w2 through oc16w6, oc4c160/192/224 and mix-ocr.
[C-DAC run ledger](data/cdac-runs.csv) · ocr-default, ocr8 and cap128.

[Back to contents](#report-contents)

<a id="page-7"></a>

## 07 / OCR — Bodhan page evaluation

**A higher token limit helped printed pages**

> [!NOTE]
> **What changed**
> The model reads each part of a page separately.
> A low token limit can stop it before the last line.
> We raised the limit and kept the same model, checkpoint decoder and batch of 16 crops.

On 1,050 pages, raising the limit from 160 to 512 tokens cut character error from 34.01% to 20.38%.
On the 951 pages outside the pilot, it fell from 33.96% to 21.58%.

### Same 99 pages and 518 crops  /  four workers on one A100

| Tokens per crop | Crops at limit | Pages affected | Char. error | Mean (s) | p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 160 | 62 | 40 | 34.42% | 4.18 | 8.31 |
| 320 | 24 | 19 | 17.86% | 5.97 | 13.77 |
| 512 | 6 | 6 | 11.16% | 6.77 | 20.42 |

A crop at the limit had no end marker.
Times cover local page processing, including first calls.
The 512-token p95 exceeded 15 seconds.
Page 6 uses a different dataset.

### Full pages  /  original references and unfiltered Markdown

| Source · tokens | Pages | Empty | Char. edits | Characters | Char. error | Word error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Printed · 160 | 500 | 3 | 268,009 | 677,678 | 39.55% | 43.52% |
| Printed · 512 | 500 | 3 | 152,492 | 677,678 | 22.50% | 25.16% |
| Handwriting · 160 | 550 | 0 | 16,564 | 159,021 | 10.42% | 30.86% |
| Handwriting · 512 | 550 | 0 | 18,036 | 159,021 | 11.34% | 32.15% |
| All pages · 160 | 1,050 | 3 | 284,573 | 836,699 | 34.01% | 41.34% |
| All pages · 512 | 1,050 | 3 | 170,528 | 836,699 | 20.38% | 26.36% |

Use 512 for offline print.
Keep 160 for handwriting, where three pages with long repeats outweighed gains on ten others.
At 128 tokens and a batch of eight, changing only the token decoder left the pilot at 40.08% character error.

### Repeated characters can inflate the error rate

Two Kannada pages contained long repeats in fields labelled as placeholders.
Shortening these runs cut overall character error to 15.15%.
Only these two scores changed.

The two pages informed the filter design.
It had no effect on 936 pages outside the pilot and error review.
Flag long repeats for review because a real form may need a long line.

**Evidence**
[Decoder trials](data/cdac-decoding.csv) and [Bodhan scores](data/cdac-bodhan.csv).
Dataset bodhan-ai/indic-ocr-sample-data.
The 512-token result combines the 99-page pilot with 951 other pages across three A100s.

[Back to contents](#report-contents)

<a id="page-8"></a>

## 08 / TTS — Playback under load

**Speech playback varied across server starts**

> [!NOTE]
> **What changed**
> The server generates audio codes.
> The decoder converts those codes into sound while generation continues.
> Turning off TF32 in the decoder reduces rounding differences between streamed audio and the full waveform.

Two 12-client trials passed all 48 requests.
Neither setting repeated that result on a fresh server.
At 16 clients, the fastest run delivered 16.07 audio seconds per second in total with one late start.

| Test | Clients | Valid | In target | Start (s) | Stalls | Per stream | Audio s/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B · 0.8 | 12 | 48 | 47/48 | 1.28 | 0 | 1.44× | 12.90 |
| B · 0.8 | 16 | 43 | 32/48 | 1.48 | 4 | 1.26× | 6.45 |
| C · 0.8 | 16 | 48 | 47/48 | 1.42 | 0 | 1.32× | 16.07 |
| D · 0.8 | 16 | 38 | 36/48 | 1.48 | 0 | 1.31× | 8.77 |
| D · 0.8 | 12 | 48 | 48/48 | 1.28 | 0 | 1.42× | 13.07 |
| E · 1.0 | 12 | 48 | 48/48 | 1.30 | 0 | 1.36× | 12.78 |
| F · 0.8 | 12 | 45 | 45/48 | 1.29 | 0 | 1.43× | 6.98 |
| F · 0.8 repeat | 12 | 27 | 27/48 | 1.36 | 0 | 1.41× | 10.88 |
| G · 1.0 | 12 | 38 | 38/48 | 1.28 | 0 | 1.34× | 12.40 |
| G · 1.0 repeat | 12 | 46 | 46/48 | 1.33 | 0 | 1.32× | 8.99 |

Audio s/s is total valid output per wall second.
Start shows the p95 scheduled wait for audible speech on valid clips.
Per stream is the median speed after playback starts.
Stalls counts valid clips that ran out of audio.

### What counts as a successful request

Every planned request must produce valid audio, start within 1.5 s, avoid stalls and sustain at least 1.2× playback speed.
We count failures and requests skipped after a stop against the target.
Sound begins at the first 20 ms frame at or above −40 dBFS.

### What changed between servers

B, C, D and F used 32 slots on GPU 1, eight frames per flush and 0.50 s of buffer.
E and G used 12 slots on GPU 0, seven frames per flush and 0.40 s of buffer.
All used eight frames of lookahead.
Only B cached shared prefixes in this table.

In the four F and G runs, three requests hit the generation cap, six failed the PCM16 check and 27 never started.
The streamed signal must match full decoding within one PCM16 step.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · t1e12/16, t2n16, t3n16/12, t4x12, t5 and t6.
The test column gives the server and sampling temperature.
One pass uses 12 distinct prompts.

[Back to contents](#report-contents)

<a id="page-9"></a>

## 09 / TTS — Separate decoding and intelligibility

**A second GPU started speech sooner**

> [!NOTE]
> **What changed**
> Disaggregation puts code generation on GPU 1 and waveform decoding on GPU 2.
> The two stages can then run at the same time on separate devices.
> The generator still decides when the speech ends.

In the 24-request comparison, moving decoding to a second GPU reduced the p95 wait by 0.23 s.
The split test had three incomplete generations and one fewer successful request.

### Twelve clients  /  same generation server and playback settings

| Test | Clients | Valid | In target | Start (s) | Stalls | Per stream | Audio s/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Local | 12 | 22 | 22/24 | 1.27 | 0 | 1.39× | 6.06 |
| Split | 12 | 21 | 21/24 | 1.05 | 0 | 1.75× | 5.67 |
| Split | 12 | 10 | 10/12 | 1.05 | 0 | 1.79× | 3.21 |
| Local | 12 | 11 | 11/12 | 1.13 | 0 | 1.44× | 3.30 |

All four rows used temperature 0.6, eight frames per flush, eight frames of lookahead and a 0.50 s buffer.
The earlier native model reached 1.075× for one stream.
Code generation alone gave an estimated 22.11× in total at 16 clients.
Neither measures concurrent playback.

### Which requests reached the listener?

![Each bar partitions planned speech requests into those that passed, those that missed playback targets and those without valid audio.](figures/cdac-speech-delivery.png)

At 16 clients and temperature 0.9, the 12-slot server took 5.14 s to start at p95.
The 32-slot server took 1.36 s.
They used different GPUs.
The tighter cap did not solve the missed starts.

We transcribed the valid waveforms with Indic-Transcribe-Core on CPU.
At 12 clients, word error was 9.46% for D and 8.90% for E.
This check includes recognition errors.
It cannot establish naturalness or pronunciation.

Indic-Speak 3B used BF16, 4,096 context tokens, 72% memory, a seven-token stream interval, top-k 50, top-p 0.9 and a 2,520-token cap.
SNAC and Vocos used FP32 to produce 24 kHz audio.
Six prompts carry Hindi labels, five English and one Kannada.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · d1g1, d1g2, d3g2, d3g1, t3n12, t4x12, t5n12, t6x12, t3q16 and t4q16.
[C-DAC run ledger](data/cdac-runs.csv) · native and lm16.
We reversed the order of the GPU placements in the 12-request check.

[Back to contents](#report-contents)

<a id="page-10"></a>

## 10 / ASR — Concurrent transcription

**One A100 handled 44 transcription clients**

> [!NOTE]
> **What changed**
> When a request arrives, the server waits for a full batch or a short timer.
> Grouping more requests lets the GPU share one model call.
> A long clip can delay the rest of its batch.

All 3,576 uploads at 44 clients finished within two seconds across two trials.
They processed 438–448 seconds of input speech per second.
At 48 clients, one trial missed the p95 limit.

### Same 200 clips  /  BF16 on GPU 1

| Test | Clients | In 2 s | Audio s/s | p95 (s) | p99 (s) | Word error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 / 5 ms | 16 | 200/200 | 173.9 | 1.52 | 1.70 | 12.52% |
| 8 / 5 ms | 20 | 160/200 | 162.4 | 2.18 | 2.24 | 12.52% |
| 20 / 5 ms | 20 | 116/200 | 139.1 | 2.88 | 2.89 | 12.52% |
| 20 / 80 ms | 20 | 200/200 | 224.2 | 1.78 | 1.78 | 12.52% |
| 32 / 80 ms | 32 | 200/200 | 316.8 | 1.71 | 1.72 | 12.50% |
| 40 / 80 ms | 40 | 200/200 | 357.7 | 1.92 | 1.93 | 12.48% |

Test shows batch cap and timer.
At 20 clients with a cap of 20, raising the timer let batches fill.
The p95 queue delay fell from 1.92 s to 5 ms.
All rows used the same ReadNet and FLEURS clips, seed 0.

### Longer runs  /  all 298 eligible clips in different orders

| Test | Clients | In 2 s | Audio s/s | p95 (s) | p99 (s) | Word error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 2 | 40 | 894/894 | 413.9 | 1.73 | 1.92 | 13.95% |
| Seed 4 | 40 | 1708/1788 | 411.9 | 1.73 | 2.29 | 13.97% |
| Seed 5 | 40 | 1748/1788 | 416.4 | 1.68 | 2.30 | 13.98% |
| Seed 4 | 44 | 1788/1788 | 447.6 | 1.83 | 1.89 | 13.99% |
| Seed 5 | 44 | 1788/1788 | 438.2 | 1.77 | 1.78 | 13.96% |
| Seed 4 | 48 | 1740/1788 | 459.6 | 1.88 | 2.38 | 14.00% |
| Seed 5 | 48 | 1548/1788 | 421.6 | 2.36 | 2.43 | 13.96% |
| Seed 4 | 52 | 1629/1788 | 448.8 | 2.49 | 2.52 | 13.98% |
| Seed 4 | 64 | 1404/1788 | 500.6 | 2.27 | 2.50 | 13.96% |
| Mixed | 44 | 6722/6854 | 437.6 | 1.80 | 2.04 | 13.96% |

Batch cap equals clients with an 80 ms timer.
All requests must complete and p95 must be at most 2 s.
Seed identifies input order.
Audio s/s totals all clients.
The two 44-client trials used GPUs 0 and 2 separately.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · a08, am20, aw20/32/40, ac40, ax, ay, az and mix-asr.
The eligible clips are mono 16 kHz PCM16 up to 30 s.

[Back to contents](#report-contents)

<a id="page-11"></a>

## 11 / ASR — Precision, batching and error rates

**Faster processing can still deliver less on time**

> [!NOTE]
> **What changed**
> We tested two changes separately.
> We switched the model from BF16 to FP16.
> In another test, we kept BF16 and prepared audio features together in memory instead of using one temporary file per upload.

At 40 clients, preparing audio in memory raised raw throughput by 0.7%.
But 40 requests finished late.
The standard path delivered 414 audio seconds per second on time, compared with 398 for the new path.

### Matched precision and input processing checks

| Test | Clients | In 2 s | Audio s/s | p95 (s) | p99 (s) | Word error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 28 | 298/298 | 373.2 | 1.48 | 1.49 | 13.96% |
| FP16 | 28 | 214/298 | 233.7 | 2.63 | 2.63 | 13.94% |
| BF16 | 32 | 266/298 | 329.7 | 2.08 | 2.08 | 14.00% |
| FP16 | 32 | 234/298 | 271.8 | 2.61 | 2.62 | 13.96% |
| Standard | 40 | 894/894 | 413.9 | 1.73 | 1.92 | 13.95% |
| In memory | 40 | 854/894 | 416.8 | 1.72 | 2.03 | 13.95% |

The precision check used one pass with seed 1 and a 40 ms wait.
The last two rows used three passes with seed 2 and 80 ms.
Faster input preparation also changed feature padding.
The error counts did not match exactly.

### Word errors on the 40-client standard run

| Language | Word edits | Words | Word error | Char. error |
| --- | ---: | ---: | ---: | ---: |
| Hindi | 1,330 | 12,921 | 10.29% | 4.50% |
| Marathi | 1,092 | 5,190 | 21.04% | 8.71% |
| Kannada | 387 | 2,028 | 19.08% | 6.04% |

The scorer normalized Unicode and case, removed punctuation and excluded spaces from character counts.
It divided total edits by total reference length.
Replaying clips increases load without adding new language evidence.

Two of 300 files did not meet the service criteria.
The 200-clip sample contains 102 Hindi, 65 Marathi and 33 Kannada clips.
Its 12.52% word error cannot be compared directly with scores on 298 clips.
The earlier batch-one replay joined recordings with silence and measured local calls.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · a28/32, af28/32, ac40 and p40.
[Language scores](data/cdac-asr-languages.csv) · ac40.
[C-DAC run ledger](data/cdac-runs.csv) · confirm8 and asr-full.

[Back to contents](#report-contents)

<a id="page-12"></a>

## 12 / ASR — Bodhan speech evaluation

**Beam search saved 60 word edits on 500 clips**

> [!NOTE]
> **What changed**
> The default decoder chooses one continuation at each step.
> Beam search keeps three candidates before choosing the final transcript.
> We also tried mixed writing mode and shorter audio segments separately.

All 500 clips produced text.
Native decoding made 8,527 edits in 51,102 words (16.69%).
Beam search made 8,467 (16.57%) on the same clips.

![Word error varied by source. Svarah had 10.43% across 46 clips and MUCS had 35.01% across 32.](figures/cdac-bodhan-speech.png)

### Same 80 clips  /  three FP16 workers on one A100

| Decoder | Word edits | Word error | MUCS error | Mean (s) | p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 1,831 | 22.83% | 35.01% | 3.09 | 11.95 |
| Three beams | 1,817 | 22.65% | 35.16% | 3.73 | 13.36 |
| Mixed script | 1,840 | 22.94% | 34.99% | 2.51 | 10.06 |
| Short segments | 1,847 | 23.03% | 35.13% | 2.99 | 12.48 |

We supplied the language and tested in a fixed order on all 32 MUCS clips and 12 from each other source.
Beam search took 21% longer per clip on average.
Keep native decoding for live use.

### The same word in a different script counts as an error

The MUCS references contain 743 words written entirely in Latin letters.
None of the four settings produced a Latin letter on these clips.
Those words account for at least 743 of the 1,194 native word edits.

A word in Devanagari counts as a mismatch against the same word in Latin letters.
An audio review is needed to separate script differences from misheard words.
We kept the original references and scoring rules.

**Evidence**
[Decoder trials](data/cdac-decoding.csv) and [Bodhan scores](data/cdac-bodhan.csv) · bs500, dataset bodhan-ai/asr-eval-500, 23 language codes.
The source plot uses native decoding.

[Back to contents](#report-contents)

<a id="page-13"></a>

## 13 / Notes — Three services on one node

**Three A100s ran three different services**

> [!NOTE]
> **What changed**
> GPU 0 served tutoring, GPU 1 read documents and GPU 2 transcribed speech.
> Each service had a dedicated card, while all shared the CPU and host memory.

The three loads overlapped for about 208 seconds.
The rates cover each service’s full test.
The graph, peak memory and mean board power cover only the common interval.

| Workload | Load | In target | Total rate | Peak GiB | Mean W |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tutor | 13 | 559/559 | 241.9 tok/s | 37.0 | 248 |
| OCR | 4 | 160/160 | 0.596 pages/s | 17.9 | 162 |
| ASR | 44 | 6722/6854 | 437.6 audio s/s | 7.6 | 199 |

Load means active clients for tutoring and speech recognition, or processes for OCR.
The three units describe different kinds of work.
Each rate includes all clients of that service.

### How often was each GPU busy?

![GPU busy time sampled once per second on each card while all three workloads ran.](figures/cdac-node-load.png)

A busy reading of 100% means at least one GPU kernel was running throughout the sample.
It does not tell us how many arithmetic units were in use.
Memory allocation includes space the server reserves for later requests.

### Latency over the full runs

The tutor used a 4,096-token history threshold.
Its p95 was 1.66 s to start and 51.4 ms per token.
OCR used 160 tokens per crop and took 12.26 s per page at p95.
ASR passed at 1.80 s, but 132 uploads exceeded 2 s and p99 reached 2.04 s.

**Evidence**
[Tuning ledger](data/cdac-tuning.csv) · mix-tutor, mix-ocr and mix-asr.
[GPU traces](data/cdac-gpu.csv) · one-second NVIDIA samples on cn14.
The speech synthesis model did not run during this test.

[Back to contents](#report-contents)

<a id="page-14"></a>

## 14 / Notes — Hardware and reproducibility

**How to read the evidence**

These measurements describe Airawat node cn14 under closed-loop load.
Each client submitted the next request after its previous response.
Tests could share the host while using different cards.

### Platform and runtime

| Component | Measured configuration |
| --- | --- |
| Host | Two CPU sockets, Intel Xeon Gold 6538Y+, 128 logical CPUs |
| GPU | Three A100 PCIe cards, 40,960 MiB each, MIG off |
| Placement | GPU 0 on socket 0, GPUs 1 and 2 on socket 1 |
| Software | Driver 595.71.05, Python 3.12, PyTorch 2.11.0+cu130 |
| Inference | Transformers 5.12.1, vLLM 0.23.0, CUDA graphs |

### Revisions and file digests

| Input or model | Revision or SHA-256 prefix |
| --- | --- |
| google/gemma-4-31B-it-qat-w4a16-ct | 52f3f65bc7a02d55 |
| bodhan-ai/indic-ocr | cd50d301d0e17e8e |
| bodhan-ai/indic-speak | 76e0814f189321ef |
| hubertsiuzdak/snac_24khz | d73ad176a12188fc |
| bodhan-ai/indic-transcribe-core | e083ab7dfeeddcb5 |
| bodhan-ai/asr-eval-500 | 02bce42859841fd8 |
| bodhan-ai/indic-ocr-sample-data | 8e0908e305650cb9 |
| OmniDocBench snapshot | aa1ee96d106dbe53 |
| ShareGPT V3 cleaned split | 35f0e213ce091ed9 |
| ReadNet and FLEURS manifest | 55c210eac5953d9e |

### What the tests establish

Each limit applies to the tested model, prompt lengths, traffic and hardware.
A timing pass does not certify accuracy.
We report observed edit rates and compare matched inputs.
The tests had no agreed business threshold for word or character error.

The ledgers contain aggregate data.
They exclude input pages, recordings, prompts and model responses.
Each full Bodhan run scored each item once.
The serving tests reuse inputs to measure latency under load.

**Evidence**
Run cn14-sweep-20261216-V5gmmhsD.
Earlier measurements come from cdac-20261215-r1 and its archives.
[Tuning ledger](data/cdac-tuning.csv) and [C-DAC run ledger](data/cdac-runs.csv).
See the [reproduction guide](reproduction.md) for methods and definitions.

[Back to contents](#report-contents)
