# C-DAC Airawat   /   NVIDIA A100 — inference benchmark report

Proximal  ·  15 December 2026  ·  Historical run   ·   29 October

## 01   /   Historical baseline — Transcription ran at 52 times real time

The C-DAC system transcribed 147.2 minutes of audio in 169.9 seconds.
This is the strongest result in the archive.
Speech synthesis ran just above playback speed, and even one OCR worker missed the current page latency target.

### Only transcription met the current timing target

| Workload | Saved result | Project target | Difference |
| --- | ---: | ---: | ---: |
| Transcription, batch 1 | 1.15 s p95 | At most 2.00 s | 0.85 s below |
| Speech synthesis, 1 stream | 1.10× real time | At least 1.20× | 0.10× short |
| OCR, 1 worker | 31.44 s p95 | At most 15.00 s | 16.44 s over |

The comparison applies current project targets to saved values.
The 95th percentile (p95) describes slower requests.
The original sample counts for the speech latency percentiles are unavailable.

### What the two speech tests measured

| Measure | Transcription | Speech synthesis |
| --- | ---: | ---: |
| Workload | 20 s utterance setting | 36 items |
| Audio duration | 8,832 s input | 391 s output |
| Audio seconds per wall second | 52.0 | 1.1 |
| 95th percentile latency | 1.15 s | 29.2 s |
| Peak memory reported | 2.3 GiB | 6.7 GiB |

The Hugging Face recognizer ran at batch size one.
Its median latency was 0.39 s.
The saved word error rate was 10.8% and character error rate was 5.3%.
The archive lacks the reference counts, language mix and scoring rules needed to compare accuracy with another system.

The synthesizer took a median of 0.93 seconds per second of audio and generated 7.3 characters per audio second.
The archive gives no time to first sound, playback gaps or listening scores.
The 29.2 s figure measures request latency.

### How much of the original run can we verify?

Three saved summaries identify the same Airawat node and three visible 40 GB A100 PCIe cards with driver 595.71.05.
The files do not specify how many cards each job used.
The reported speed is the measured job rate.
Dividing it by three would give an unsupported per-card estimate.

The repository retains these summaries as test fixtures.
The test script uses a mock server for language and batched speech.
No measured language results were available.
The report excludes simulated outputs and demo costs.

**Evidence**
Repository at de0e497 · tests/fixtures/asr.json, tts_hf.json and ocr.json.
The comment in tests/test_end_to_end.sh identifies 29 October without a year.
Targets come from config/spec.yaml.

## 02   /   Document processing and next tests — More workers added delay with little gain

Two workers raised the recorded OCR rate from 0.11 to 0.12 pages per second.
At eight workers the rate was still 0.12.
The 95th percentile reached 220.2 seconds and the run recorded four errors.
Start the next test with one worker.

### The page rate flattened after two workers

| Workers | Pages/s | Median (s) | p95 latency (s) | Blocks/page | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.11 | 6.26 | 31.44 | 13.6 | 0 |
| 2 | 0.12 | 10.57 | 55.78 | 13.6 | 0 |
| 4 | 0.12 | 20.65 | 109.70 | 14.1 | 0 |
| 8 | 0.12 | 41.59 | 220.20 | 14.1 | 4 |

The rates are rounded to two decimal places.
Error counts cannot be converted to failure percentages without the number of attempts.

From one to eight workers, median latency grew 6.6 times and p95 grew 7.0 times.
Even the best p95 was 2.10 times the 15 s target.
The timings justify checking queue delay, page complexity and recognition time separately.
They do not identify which stage caused the delay.

### What to measure when access returns

First, run transcription on a fixed set of 200 labeled clips.
Use one warm worker.
Test one and two clients at batch one, then two clients at batch two.
Record the fraction within two seconds and compare the same transcripts across all runs.

Next, test one and two OCR workers on the same 20 labeled pages.
Save page IDs, block counts, time in each stage and text errors.
Increase the worker count only if all pages finish and p95 stays within 15 seconds.

For speech output, use a fixed set of 12 prompts in streaming and buffered modes.
Measure first audible sound and stalls per request.
For tutoring, start with two clients and record prompt lengths, cache settings, first-token delay and time per output token.

### Build a baseline that another team can check

Save the model and dataset revisions, actual GPU assignment, engine version and request log for each run.
Repeat each candidate on fresh servers and keep failed attempts.
The historical summaries support a starting configuration.
They cannot establish a maximum user count or a hardware ranking.

**Evidence**
Repository · tests/fixtures/ocr.json, tests/test_end_to_end.sh and config/spec.yaml.
The OCR summary lists 20 inputs.
It omits the number of attempts per level and the original pages.
