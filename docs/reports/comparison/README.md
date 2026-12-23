# Inference across three GPU systems

Proximal · 17 December 2026 · Adani L40S, C-DAC A100 and Intel Arc Pro B70

[Open PDF](hardware-comparison.pdf) · [Conclusions](#page-12) · [Glossary](../../reference/glossary.md)

<a id="contents"></a>

## Executive summary

C-DAC served the most simultaneous tutoring and transcription clients within the tested limits.
Intel nearly matched its speech recognition accuracy.
For live speech synthesis, no system passed consistently.

| Workload | Measured result | What limits the result |
| --- | --- | --- |
| LLM | Two A100s served 24 short sessions. Four B70s served 21 for 15 minutes. | Both delivered 18.2 tokens/s per stream. One L40S served two long sessions. |
| OCR | One A100 processed 0.689 English pages/s. Two L40S workers read 0.340 Nayana pages/s. | Page sets differ. B70 cut Nayana region error to 39.40%, but long runs reset. |
| TTS | At 12 clients, two A100 settings each passed all 48 prompts on one GPU. | Fresh runs missed. Every valid stream in the L40S and B70 comparisons stalled. |
| ASR | One A100 served 44 clients within two seconds. One B70 sustained 20 at the p95 target. | Just one word edit separated their native scores on 500 Bodhan recordings. |

Rates cover the full deployment unless marked per stream.
Evidence through 16 December 2026.
The comparison covers tested configurations.
There is no common cost or energy baseline.

## Contents

| Page | Section | Topic |
| ---: | --- | --- |
| [02](#page-2) | Scope | [How to compare the runs](#page-2) |
| [03](#page-3) | LLM · Language models | [Interactive tutoring](#page-3) |
| [04](#page-4) | LLM · Language models | [Batch speed and answer checks](#page-4) |
| [05](#page-5) | OCR · Document recognition | [Page speed and layout](#page-5) |
| [06](#page-6) | OCR · Document recognition | [Whole-page accuracy](#page-6) |
| [07](#page-7) | TTS · Speech synthesis | [Live playback](#page-7) |
| [08](#page-8) | TTS · Speech synthesis | [Decoder placement and speech quality](#page-8) |
| [09](#page-9) | ASR · Speech recognition | [Concurrent transcription](#page-9) |
| [10](#page-10) | ASR · Speech recognition | [Multilingual accuracy](#page-10) |
| [11](#page-11) | Operations | [Mixed load and GPU reliability](#page-11) |
| [12](#page-12) | Decision | [Conclusions by workload](#page-12) |

<a id="page-2"></a>

## 02 / Scope — How to compare the runs

**Which results can we compare?**

We compare quality on shared inputs where possible.
Capacity belongs to the tested configuration, including the model, software, load and number of cards.

> [!NOTE]
> Read two measures together.
> Total throughput tells you how much the system delivered.
> Per-stream speed and delay tell you what one person experienced.

### Three hosts, different ways to use the cards

| Site | Available hardware | How the tests used it |
| --- | --- | --- |
| Adani | 1 × NVIDIA L40S, 48 GB | One GPU per workload. Archived trials through 3 December. |
| C-DAC | 3 × NVIDIA A100 PCIe, 40 GiB each | One card per service or two for Gemma. Three cards also ran separate services together. |
| Intel | 4 × Arc Pro B70, 32 GB each | Two or four for Gemma. One each for OCR and ASR. Two for split speech synthesis. |

### Where the comparison is strongest

| Test | Shared inputs | What the result supports |
| --- | --- | --- |
| LLM | Same short tutoring prompt shape on A100 and B70 | Compare deployments. Context limits, precision, GPU counts and test duration differ. |
| OCR | 20 Nayana pages on L40S and B70. 99 Bodhan pages on A100 and B70. | Compare region error on Nayana and whole-page error on Bodhan separately. |
| TTS | Indic-Speak with 12-prompt test sets | Check playback failures. Start definitions and decoder placement differ. |
| ASR | 500 Bodhan clips on A100 and B70 | Compare pooled word edits. Separate online trials measure upload speed. |

### Reading the units

At the 95th percentile (p95), roughly 95% of requests finish within the stated time.
For example, a 2 s p95 can still leave some users waiting longer.
A client is an active request source.
An OCR worker is a process that reads pages.

Word and character error rates (WER and CER) divide insertions, deletions and substitutions by reference words or characters.
Lower is better.
Insertions can take a score above 100%.
Repeated inputs add load without adding new examples.

**Evidence** A · pp. 2–6    /    C · pp. 3–14    /    I · pp. 7–16    /    B · trials 0–139

[A · Adani](../adani-l40s/README.md) · [C · C-DAC](../cdac-a100/README.md) · [I · Intel](../intel-b70/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv)

[Back to contents](#contents)

<a id="page-3"></a>

## 03 / LLM — Interactive tutoring

**Short lessons supported more active users**

Two A100s served 24 short tutoring sessions in two runs.
Four B70s served 21 for 15 minutes with every turn on time.
Both delivered a median of 18.2 tokens/s per stream.

> [!NOTE]
> A turn passes if the first token arrives within 3 seconds and each later token takes at most 60 ms on average.
> Aim for at least 95% of turns within both limits and fewer than 1% errors.

### Gemma 4 31B   /   2,560 shared tokens, 192 new, 128 generated

| Deployment | Clients | In time | Total tok/s | Stream tok/s | First p95 s | ms/token p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 A100 | 13 | 286/286 | 242.1 | 22.1 | 1.66 | 51.4 |
| 2 A100 | 24 | 202/202 | 390.6 | 18.2 | 1.44 | 57.7 |
| 2 A100 repeat | 24 | 486/486 | 388.4 | 18.2 | 0.94 | 57.9 |
| 2 A100 | 26 | 251/286 | 394.3 | 17.0 | 1.27 | 61.9 |
| 4 B70 | 21 | 2,436/2,436 | 348.0 | 18.2 | 0.70 | 57.68 |
| 4 B70 | 23 | 2,419/2,530 | 361.3 | 17.2 | 0.71 | 59.77 |
| 4 B70 | 24 | 272/336 | 369.6 | 16.8 | 1.72 | 61.04 |

Stream speed is the median after the first token.
The 24-client A100 windows lasted 70 and 165 seconds.
B70 ran 21 and 23 clients for 900 seconds each.
Its 23-client run passed with just 0.23 ms to spare per token.

### Long lessons   /   12,000 shared tokens, 1,000 new, 1,000 generated

| Deployment | Clients | In time | Total tok/s | Stream tok/s | First p95 s | ms/token p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 L40S | 2 | 16/16 | 56.8 | 29.3 | 1.18 | 34.15 |
| 1 L40S | 4 | 21/28 | 99.1 | 26.5 | 3.27 | 39.13 |
| 1 A100 | 2 | 6/6 | 71.6 | 39.1 | 2.77 | 26.3 |
| 1 A100 | 3 | 5/9 | 96.2 | 36.3 | 4.08 | 29.0 |
| 2 A100 | 5 | 45/45 | 183.8–187.5 | 40.2–41.0 | 2.13–2.35 | 25.5–25.8 |
| 2 A100 | 6 | 18/18 | 215.8 | 38.6 | 2.36 | 27.0 |

The five-client row combines two trials.
Six passed once.
Both single-card systems passed at two clients.
L40S started sooner and A100 generated faster.
L40S has no matching short-lesson result.

All three used 4-bit Gemma weights.
A100 used BF16 and a 16,384-token limit.
B70 used FP16 and 4,096 tokens for short lessons.
L40S used a 16,384-token limit.

**Evidence** A · p. 2    /    C · pp. 3–5, dual-s, dual-repeat, dual-edge, lt4k    /    B · trials 70, 115, 127

[A · Adani](../adani-l40s/README.md) · [C · C-DAC](../cdac-a100/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv)

[Back to contents](#contents)

<a id="page-4"></a>

## 04 / LLM — Batch speed and answer checks

**Peak throughput can hide a long wait**

At peak batch throughput, the A100 pair missed the timing target on 154 of 400 requests.
Four B70s completed a 512-client burst, but p95 time to the first token exceeded two minutes.

> [!NOTE]
> A larger batch shares work across clients.
> Once the server runs out of room for active requests, new requests wait.
> The fastest batch can be a poor choice for an interactive lesson.

### ShareGPT   /   output across all cards, excluding input tokens

| Deployment | Clients | Done | Total tok/s | First p95 s | In time | Blank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 L40S | 16 | 400 | 365.8 | 0.46 | 395 | — |
| 1 A100 | 16 | 400 | 452.8 | 0.51 | 396 | 19 |
| 2 A100 · pair A | 32 | 400 | 788.4 | 0.73 | 393 | 19 |
| 2 A100 · pair B | 32 | 400 | 789.6 | 1.03 | 391 | 16 |
| 2 A100 · pair A | 64 | 400 | 969.8 | 3.63 | 246 | 19 |
| 4 B70 | 128 | 128 | 564.7 | 20.82 | — | — |
| 4 B70 | 512 | 512 | 697.7 | 132.69 | — | 26 |

A dash means the measure was unavailable.
The B70 burst sent one request per client.
Similar dataset names do not guarantee identical requests.
Forced output lengths can include blank text.

![A100 pair A. From 32 to 64 clients, total output rose from 788.4 to 969.8 tokens/s while the share on time fell from 98.25% to 61.50%.](figures/compare-llm.png)

### What changed on each host

| Host | Optimization | Measured trade-off |
| --- | --- | --- |
| L40S | Replay GPU operations with CUDA graphs. | On 32 fixed requests the two-run mean rose from 103.3 to 237.4 tokens/s. Only 15 of 32 texts matched the first eager run in each graph test. |
| A100 | Let the model verify proposed tokens from its prompt. | At 12 clients the first token arrived 0.46 s earlier at p95. Median stream speed fell from 22.9 to 19.4 tokens/s. Both FP8 cache options failed at startup. |
| B70 | Limit active sequences to 20 at 24 clients. | Token p95 improved to 56.28 ms, but the first token took 5.09 s at p95. Queueing moved the delay to the start. |

### Answer quality remains an open question

Three A100 configurations each got 32 of 32 addition questions right with normal stopping.
Exact text matches on L40S measure repeatability.
No shared test assessed explanation quality or teaching accuracy across all three hosts.

**Evidence** A · pp. 2–3    /    C · pp. 2, 4–5, pair32, pair64, lsp-s    /    I · pp. 2–4    /    B · trial 124

[A · Adani](../adani-l40s/README.md) · [C · C-DAC](../cdac-a100/README.md) · [I · Intel](../intel-b70/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv)

[Back to contents](#contents)

<a id="page-5"></a>

## 05 / OCR — Page speed and layout

**The same pages reveal a speed trade-off**

On 20 Hindi and Kannada pages, a single B70 worker read 0.280 pages/s and a single L40S worker read 0.171.
Adding a second worker helped the L40S.
A driver reset cut one two-worker B70 test short.

> [!NOTE]
> IndicOCR locates paragraphs.
> The recognizer reads the cropped regions.
> The checkpoint decoder converts token IDs to text using the model’s own spacing rules.
> Missed regions still count as errors.

### Nayana Natural   /   same 20 pages, checkpoint decoder

| Host | Workers | Crops | Token cap | Done | Pages/s | p95 s | Region CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L40S | 1 | 8 | 128 | 20/20 | 0.171 | 11.09 | 47.51% |
| L40S | 2 | 8 | 128 | 20/20 | 0.312 | 10.59 | 47.51% |
| L40S + FLA | 2 | 8 | 128 | 20/20 | 0.340 | 9.51 | 47.51% |
| B70 | 1 | 8 | 128 | 20/20 | 0.280 | 6.15 | 47.48% |
| B70 | 2 | 4 | 128 | 20/20 | 0.364 | 11.69 | 47.51% |
| B70 | 2 | 8 | 128 | 11/20 | — | — | — |
| B70 | 1 | 8 | 256 | 20/20 | 0.188 | 9.35 | 39.40% |

Crops are regions per batch.
The cap is per crop.
Both recognizers used BF16.
Hash ba5c99a380f2 identifies the shared image and annotation list.
Rates are totals per GPU.
The p95 target was 15 seconds.

### What limited accuracy and reliability

On L40S the checkpoint decoder cut region CER from 54.42% to 47.51%.
Flash Linear Attention (FLA) then raised two-worker speed by 9%.
On B70 only 75 of 143 regions matched.
Raising the cap helped recognition, but resets stopped both 100-page trials.

### A100   /   different test on 20 English OmniDocBench pages

| Workers | Crops | Token cap | In 15 s | Pages/s | p95 s | Region CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 16 | 128 | 20/20 | 0.542 | 6.53 | 49.10% |
| 4 | 16 | 128 | 80/80 | 0.689 | 10.16 | 49.10% |
| 4 with other services | 16 | 160 | 160/160 | 0.596 | 12.26 | 47.86% |

A100 used FP32 layout and BF16 recognition with FLA and causal convolution.
The last run shared the host with tutoring and ASR on other GPUs.
The English pages and repeated requests prevent a direct three-way speed ranking.

**Evidence** A · p. 4    /    I · pp. 7–8    /    B · trials 18, 76, 96, 107, 117, 126    /    C · p. 6, oc16w4r, mix-ocr

[A · Adani](../adani-l40s/README.md) · [I · Intel](../intel-b70/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv) · [C · C-DAC](../cdac-a100/README.md)

[Back to contents](#contents)

<a id="page-6"></a>

## 06 / OCR — Whole-page accuracy

**Extra tokens helped print more than handwriting**

On the 99-page Bodhan pilot, B70 had 735 fewer character edits than A100 at the same token limit.
On A100, allowing more output reduced errors far more than switching the token decoder.

> [!NOTE]
> A low token limit can cut off a long paragraph.
> A higher limit also lets a repeated character run longer.
> Full-page scoring includes layout order, spaces, case and punctuation after Unicode and whitespace normalization.

### Bodhan pilot   /   128 tokens per crop, eight crops per batch

| Input | Pages | B70 edits | A100 edits | Ref. chars | B70 CER | A100 CER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Printed | 66 | 37,101 | 37,816 | 87,591 | 42.36% | 43.17% |
| Handwritten | 33 | 836 | 856 | 8,886 | 9.41% | 9.63% |
| Pooled | 99 | 37,937 | 38,672 | 96,477 | 39.32% | 40.08% |

Both runs selected three images per source and language by path hash.
Pooled WER was 46.03% on B70 and 46.70% on A100.
These are small samples.
Intel’s wider 166-page print sample scored 39.91% CER.
Adani has no equivalent Bodhan score.

### A100   /   same 99 pages, 16 crops per batch

![Raising the cap from 160 to 512 lowered CER from 34.42% to 11.16% and raised local p95 from 8.31 to 20.42 seconds.](figures/compare-ocr.png)

At 320 tokens the pilot stayed within 15 s at p95.
At 512 it exceeded the limit.
These times cover local calls, including first calls.
They exclude network and service queues.

### All 1,050 pages on A100   /   160 versus 512 tokens

Printed CER fell from 39.55% to 22.50% on 500 pages.
Handwriting CER rose from 10.42% to 11.34% on 550.
Pooled CER fell from 34.01% to 20.38%.
On the 951 pages outside the pilot it fell from 33.96% to 21.58%.

Shortening repeated placeholders gave 15.15% overall.
Only two Kannada pages improved, both used to design the filter.
We exclude that result from the recommendation.

**Evidence** Q · OCR subsets    /    C · p. 7, baseline99 and full-512    /    I · p. 9    /    D · pilot and full rows

[Q · Bodhan](../bodhan/scores.csv) · [C · C-DAC](../cdac-a100/README.md) · [I · Intel](../intel-b70/README.md) · [D · Decoder trials](../cdac-a100/data/cdac-decoding.csv)

[Back to contents](#contents)

<a id="page-7"></a>

## 07 / TTS — Live playback

**Only A100 passed complete live trials**

Two A100 settings each passed all 48 requests at 12 clients.
Fresh servers using those settings missed the target.
All valid L40S and B70 streams stalled.

> [!NOTE]
> A live request must produce valid audio, start speaking within 1.5 seconds and play without stalls.
> The A100 and B70 follow-up also require at least 1.2× playback speed.
> Unissued requests count against the plan.

### Indic-Speak   /   12 distinct prompts, repeated at different loads

| Deployment | Clients | Valid/plan | Total s/s | Start p95 s | Stalled | Live pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 L40S | 2 | 12/12 | 1.11 | 1.89* | 12 | 0/12 |
| 2 B70 | 1 | 36/36 | 0.86 | 1.33–1.34 | 36 | 0/36 |
| 2 B70 | 8 | 31/36 | 1.39–1.75 | 1.44–1.46 | 31 | 0/36 |
| 1 A100 · D | 12 | 48/48 | 13.07 | 1.28 | 0 | 48/48 |
| 1 A100 · E | 12 | 48/48 | 12.78 | 1.30 | 0 | 48/48 |
| 1 A100 · C | 16 | 48/48 | 16.07 | 1.42 | 0 | 47/48 |

* L40S timed the first chunk, which may contain silence.
Other rows time audible speech.
Total s/s counts valid audio seconds per wall second across all clients.
Intel rows pool counts over three trials and show the range of rates and p95 values.

### A100   /   live passes per 48 planned requests

![The two first trials passed 48 of 48. The four fresh server trials passed 45, 27, 38 and 46.](figures/compare-tts.png)

Across the four repeat runs, 156 of 192 requests met the full target.
Three reached the token cap, six failed waveform agreement and 27 never started.
A fast first sound on the valid clips hides those failures.

At 16 clients the fastest A100 run sustained 1.32× per stream at the median, but one clip started late.
No tested platform established a repeatable, failure-free live service.

**Evidence** A · p. 5    /    C · pp. 8–9, t2n16, t3n12, t4x12, t5 and t6    /    B · trials 67, 77, 93, 98, 102, 105

[A · Adani](../adani-l40s/README.md) · [C · C-DAC](../cdac-a100/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv)

[Back to contents](#contents)

<a id="page-8"></a>

## 08 / TTS — Decoder placement and speech quality

**Generating audio and playing it are different jobs**

Moving waveform decoding to a second GPU improved the median speed of individual A100 streams.
The split deployment delivered fewer valid clips and less total audio in the paired test.

> [!NOTE]
> The generator predicts audio codes.
> The waveform decoder turns those codes into sound.
> A buffer can cover a temporary delay.
> If it empties before the next chunk arrives, the listener hears a gap.

```mermaid
flowchart TB
  G[Speech generator] -->|Audio codes| D[Waveform decoder]
  D -->|Audio samples| Q[Playback buffer]
  Q -->|Plays sound| U[Listener]
  classDef leader fill:#10b981,stroke:#047857,color:#fff
  classDef process fill:#38bdf8,stroke:#0369a1,color:#fff
  classDef lease fill:#f59e0b,stroke:#b45309,color:#fff
  classDef external fill:#64748b,stroke:#334155,color:#fff
  class G leader
  class D process
  class Q lease
  class U external
```

### A100   /   12 clients, 24 requests, temperature 0.6

| Waveform decoder | Valid | Start p95 s | Median stream | Total audio s/s |
| --- | ---: | ---: | ---: | ---: |
| Same GPU as generator | 22/24 | 1.27 | 1.39× | 6.06 |
| Separate GPU | 21/24 | 1.05 | 1.75× | 5.67 |

Both used eight frames per flush, eight frames of lookahead and a 0.50 s buffer.
A100 used BF16 for the 3B generator and FP32 for waveform decoding.
B70 used BF16 generation on GPU 2 and waveform decoding on GPU 1.
L40S streamed in BF16.

### Buffering prevented gaps at the cost of a long wait

On L40S, buffered FP16 produced 11 of 12 clips with no stalls and 13.64 s to the first chunk at p95.
On two B70s, buffering at eight clients produced 34 of 36 clips with no stalls and audible p95 of 9.55–9.77 s.
A longer B70 run returned 49 of 60.

### How closely did the speech match the prompt?

On two B70s, 101 valid clips scored 7.91% WER for one stream, 7.45% for eight streams and 8.48% for eight buffered clients.
A100 profiles D and E scored 9.46% and 8.90% on 48 valid clips each.

Transcribing synthetic speech counts recognition mistakes and excludes failed audio.
Different success rates prevent a voice quality ranking.
No equivalent L40S transcript score or human naturalness rating was available.

**Evidence** A · p. 5    /    C · pp. 8–9, local and split    /    I · pp. 10–12    /    B · 67, 73, 77, 93, 97, 98, 102, 105, 110, 123

[A · Adani](../adani-l40s/README.md) · [C · C-DAC](../cdac-a100/README.md) · [I · Intel](../intel-b70/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv)

[Back to contents](#contents)

<a id="page-9"></a>

## 09 / ASR — Concurrent transcription

**One A100 handled 44 clients on time**

At 44 clients, every A100 upload met the two-second limit across two runs.
One B70 held 20 clients below the p95 target across three longer runs.
At two clients the L40S repeat took 2.04 s at p95.

> [!NOTE]
> A batch starts when it fills or the timer expires.
> A short wait can reduce the total delay when it lets the GPU process more clips in one call.
> The service must complete all uploads and keep p95 within two seconds, including queue time.

### Indic-Transcribe-Core   /   one GPU per run

| Host | Clients | Batch | Done | Late | Total audio s/s | p95 s | WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L40S · FP32 | 2 | 1 | 200 | 63 | 15.70 | 3.18 | 14.81% |
| L40S · FP32 | 2 | 2 | 200 | 10 | 24.43 | 1.96 | 14.81% |
| L40S repeat | 2 | 2 | 200 | 12 | 25.09 | 2.04 | 14.81% |
| B70 · FP16 | 20 | 20 | 16,092 | 160 | 207.3–210.2 | 1.86–1.89 | 13.95% |
| A100 · BF16 | 44 | 44 | 3,576 | 0 | 438.2–447.6 | 1.77–1.83 | 13.96–13.99% |
| A100 · BF16 | 48 | 48 | 3,576 | 288 | 421.6–459.6 | 1.88–2.36 | 13.96–14.00% |

Completed counts pool repeated runs.
Ranges show individual runs.
B70 and A100 replayed 298 Hindi, Marathi and Kannada clips from the same ReadNet and FLEURS manifest (55c210eac595).
L40S used a separate 200-clip sample.
Late means over 2 s.

### At 20 clients, a longer batch wait reduced response time

![B70 p95 fell from 3.23 to 1.93 seconds with a 40 ms wait. A100 p95 fell from 2.88 to 1.78 seconds with an 80 ms wait.](figures/compare-asr.png)

Each pair holds the batch cap at 20.
B70 used 894 uploads per run and A100 used 200.
B70 WER stayed at 13.93% and A100 WER at 12.52% within their respective pairs.

Only three of five B70 runs passed at 21 clients.
A100 reached 500.6 audio s/s at 64, but 384 of 1,788 uploads were late.
On L40S, batching raised correct, on-time tasks from 23 to 30 of 41 Hindi clips.

**Evidence** A · p. 6    /    C · pp. 10–11, am20, aw20, ay44, az44, ax48, ay48    /    B · trials 89, 116, 119, 129–136

[A · Adani](../adani-l40s/README.md) · [C · C-DAC](../cdac-a100/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv)

[Back to contents](#contents)

<a id="page-10"></a>

## 10 / ASR — Multilingual accuracy

**One word edit separated B70 and A100**

Both GPUs returned all 500 Bodhan transcripts.
The native decoder made 8,526 word edits on B70 and 8,527 on A100.
The pooled scores do not establish an accuracy advantage for either GPU.

> [!NOTE]
> Both used the same FP16 checkpoint, supplied language codes and long-form decoding.
> We count exact word differences after normalizing case, punctuation, Unicode and whitespace.
> A different writing system can change the score.

### Bodhan ASR   /   23 languages, 51,102 reference words

| Source | Clips | Words | B70 edits | A100 edits | B70 WER | A100 WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DiarBench | 276 | 27,930 | 4,828 | 4,829 | 17.29% | 17.29% |
| FLEURS | 91 | 2,124 | 440 | 440 | 20.72% | 20.72% |
| Lahaja | 55 | 13,064 | 1,587 | 1,587 | 12.15% | 12.15% |
| MUCS | 32 | 3,410 | 1,194 | 1,194 | 35.01% | 35.01% |
| Svarah | 46 | 4,574 | 477 | 477 | 10.43% | 10.43% |
| All sources | 500 | 51,102 | 8,526 | 8,527 | 16.68% | 16.69% |

The net difference comes from DiarBench.
Equal edit totals can hide different mistakes.
Both character error rates rounded to 7.71%.
The L40S archive has no corresponding 500-clip result.

### The largest differences were between sources

MUCS scored 35.01% WER compared with 10.43% on Svarah.
The MUCS references contain 743 words in Latin letters.
None of four A100 decoder settings produced Latin letters on these clips.
Those words alone require at least 743 edits.

A word written in another script can be pronounced correctly.
Listening to the audio would distinguish these cases from words the model misheard.
The published scores keep the original references.

### Beam search saved 60 edits on A100

Keeping three candidates reduced WER from 16.69% to 16.57% across all 500 clips.
It improved 80 recordings and worsened 55.
On the 80-clip pilot the average local call rose from 3.09 to 3.73 seconds.
Test order was fixed.
Keep native decoding for live use unless the small gain justifies the cost.

**Evidence** Q · ASR source rows    /    I · p. 15    /    C · p. 12, bs500    /    D · pilot-native, full-beam

[Q · Bodhan](../bodhan/scores.csv) · [I · Intel](../intel-b70/README.md) · [C · C-DAC](../cdac-a100/README.md) · [D · Decoder trials](../cdac-a100/data/cdac-decoding.csv)

[Back to contents](#contents)

<a id="page-11"></a>

## 11 / Operations — Mixed load and GPU reliability

**Three A100s ran three services together**

C-DAC provides the strongest evidence for running tutoring, OCR and transcription on one host.
Their loads overlapped for about 208 seconds.
Speech synthesis was outside this test.

> [!NOTE]
> Assigning one service to each GPU separates the GPU workloads.
> They still share CPU and memory resources.
> Measurements from separate tests cannot be added to predict host capacity.

### C-DAC   /   measured at the same time on cn14

| Service | Card | Load | Within limits | Total rate | Peak GiB | Mean W |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tutor | 0 | 13 clients | 559/559 | 241.9 tok/s | 37.0 | 248 |
| OCR | 1 | 4 workers | 160/160 | 0.596 pages/s | 17.9 | 162 |
| ASR | 2 | 44 clients | 6,722/6,854 | 437.6 audio s/s | 7.6 | 199 |

Rates cover each full run.
Memory and power cover the overlap.
ASR p95 was 1.80 s and p99 reached 2.04 s.
Although p95 passed, 132 uploads (1.93%) exceeded two seconds.
These results do not establish continuous availability.

### Intel   /   GPU busy time can remain high after a reset

![Intel GPU 3 during the interrupted ASR run. GPU busy remained near 100% while compute fell to zero after the reset.](figures/compare-reset.png)

The extended ASR job stopped after 569 of 894 uploads.
The last sample before reset showed 93.53% compute and 3.58 GiB used out of 31.89 GiB.
A separate successful job averaged 99.62% compute.
Utilization alone cannot identify the cause.

In the separate 140-trial B70 sweep, ten OCR and two Gemma trials hit resets.
The 20-client ASR confirmations completed.
Adani tested the services separately.
There is no equivalent mixed-service result for either host.

**Evidence** C · p. 13, mix-tutor, mix-ocr, mix-asr    /    I · pp. 14, 16–17, windows trace    /    B · fault rows

[C · C-DAC](../cdac-a100/README.md) · [I · Intel](../intel-b70/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv)

[Back to contents](#contents)

<a id="page-12"></a>

## 12 / Decision — Conclusions by workload

**Where each system performed best**

For a host running several services, C-DAC has the strongest measured case.
Intel provides a longer short-lesson test and closely matched transcription accuracy.
Adani demonstrates useful gains on a single card.

> [!NOTE]
> Use the row that matches the application.
> These choices apply to the measured deployments.
> Different GPU counts, software and data prevent a universal ranking by chip, cost or energy.

### Which configuration fits the job?

| Workload | Strongest evidence | Decision and constraint |
| --- | --- | --- |
| LLM · short lessons | 2 A100 for capacity. 4 B70 for the longer run. | A100 served 24 with all 688 turns on time. B70 served 21 for 15 minutes with all 2,436 on time. Both delivered 18.2 tokens/s per stream. |
| LLM · long lessons | 2 A100 for five clients | Five passed twice and six once. At two clients both single cards passed. L40S started sooner and A100 generated faster. |
| OCR · documents | A100 for English volume. B70 for short Nayana jobs. | A100 sustained 0.689 pages/s over 80 requests. B70 reached 39.40% region CER at 256 tokens. Two L40S workers reached 0.340 pages/s at 128 tokens. No shared three-way accuracy test. |
| TTS · live speech | A100 came closest. No repeatable pass. | Two 12-client settings passed once. Fresh trials missed. Every valid B70 and L40S stream in the comparisons stalled. |
| ASR · uploads | 1 A100 for volume. 1 B70 for 20 clients. | A100 handled 44 clients and B70 handled 20 in repeated tests. L40S narrowly missed at two on repeat. Bodhan accuracy was effectively tied on B70 and A100. |

### How to use this decision

For printed Bodhan documents, 512 tokens on A100 improved accuracy at a latency cost.
Keep 160 for known handwriting.
For live speech recognition, the default decoder offers a better speed trade-off than three-beam search on this sample.

Throughput is aggregate unless labelled per stream.
Higher output rates cannot establish answer quality, speech naturalness or cost per successful request.
The tests supply no common cost or energy baseline.

**Evidence** A · Adani report    /    C · C-DAC report    /    I · Intel report    /    B · serving sweep    /    Q · Bodhan    /    D · decoder trials

[A · Adani](../adani-l40s/README.md) · [C · C-DAC](../cdac-a100/README.md) · [I · Intel](../intel-b70/README.md) · [B · B70 trials](../intel-b70/data/intel-serving.csv) · [Q · Bodhan](../bodhan/scores.csv) · [D · Decoder trials](../cdac-a100/data/cdac-decoding.csv)

[Back to contents](#contents)
