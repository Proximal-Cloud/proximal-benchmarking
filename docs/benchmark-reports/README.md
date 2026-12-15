# Inference benchmark reports

15 December 2026

[Open the combined report and page index](benchmark-index.pdf)

Use the first page to jump to any result across all three systems.
Each standalone report opens with a linked executive summary and contents.
Use the footer to switch sections.

| System | Evidence | Most useful result | Next decision |
| --- | --- | --- | --- |
| [Adani L40S](adani-l40s.pdf) · [Markdown](adani-l40s.md) | Through 3 December, archived | At 16 clients, 395/400 short requests and 0/58 tutoring turns met both timing limits. | Keep two tutoring users as the tested reference until access returns. |
| [C-DAC Airawat A100](cdac-a100.pdf) · [Markdown](cdac-a100.md) | 28 October and 5 November archives, 15 December tests on cn14 | At 16 clients, one A100 transcribed all 200 clips within 2 s each in both trials. At 20 clients, 40 clips were late. | Run a longer 16-client trial and expand the Kannada sample. |
| [Intel Arc Pro B70](intel-b70.pdf) · [Markdown](intel-b70.md) | Through 11 December, including repeats | One GPU completed the same 200 clips in three launches with identical transcripts and p95 below 2 s. | Test transcription over a longer period and monitor resets. |

## Page index

Each link opens a page in the standalone PDF.
If your viewer ignores page numbers, open the PDF and select a row on its contents page.

| Section | Adani L40S | C-DAC A100 | Intel B70 |
| --- | --- | --- | --- |
| Summary | [01 Overview](adani-l40s.pdf) | [01 Overview](cdac-a100.pdf) | [01 Overview](intel-b70.pdf) |
| LLM | [02 Tutoring and short requests](adani-l40s.pdf#page=2) | [02 Short requests and peak throughput](cdac-a100.pdf#page=2) | [02 Short requests and peak throughput](intel-b70.pdf#page=2) |
| LLM | [03 GPU tuning and context length](adani-l40s.pdf#page=3) | [03 Tutoring and conversation history](cdac-a100.pdf#page=3) | [03 Context length and memory](intel-b70.pdf#page=3) |
| LLM | — | [04 Gemma configuration](cdac-a100.pdf#page=4) | [04 Tutoring and request queues](intel-b70.pdf#page=4) |
| OCR | [04 Page speed and text accuracy](adani-l40s.pdf#page=4) | [05 Page speed and text accuracy](cdac-a100.pdf#page=5) | [05 Decoding and page layout](intel-b70.pdf#page=5) |
| OCR | — | — | [06 Multilingual page quality](intel-b70.pdf#page=6) |
| TTS | [05 Streaming and buffered playback](adani-l40s.pdf#page=5) | [06 Generation and stream speed](cdac-a100.pdf#page=6) | [07 Streaming and buffered playback](intel-b70.pdf#page=7) |
| TTS | — | [07 Playback and reliability](cdac-a100.pdf#page=7) | — |
| ASR | [06 Batching and latency](adani-l40s.pdf#page=6) | [08 Concurrent transcription](cdac-a100.pdf#page=8) | [08 Batching and service latency](intel-b70.pdf#page=8) |
| ASR | — | [09 Historical replay and scoring](cdac-a100.pdf#page=9) | [09 Multilingual speech quality](intel-b70.pdf#page=9) |
| Notes | — | [10 Hardware and reproducibility](cdac-a100.pdf#page=10) | [10 Hardware and reliability](intel-b70.pdf#page=10) |

## How to read throughput in all three reports

**Total throughput combines all clients or workers across the GPUs used in one run.**
For example, the two C-DAC A100s together generated 788.4 output tokens per second across 32 ShareGPT clients.
That figure describes the whole deployment.

| Report label | What it measures |
| --- | --- |
| Total output tok/s or total tok/s | Output tokens from all requests per second of the measurement window. |
| Median tok/s per stream | For each completed tutoring turn, divide output tokens by the time from the first token to the end of the response. Take the median across turns. |
| Total audio s/s | Seconds of input speech transcribed or valid output speech generated across all clients per elapsed second. Token-only tests label estimated audio separately. |
| Total pages/s | Pages completed by all workers per elapsed second. |
| p95 first or p95 total | The 95th percentile of individual request times to the first token or to completion. |

**Use the stream column for the speed a user sees while text appears.**
Read it with the first-token wait.
Clients can spend time waiting in a queue or waiting for the first token.
Dividing total throughput by the client count cannot recover the measured stream speed.

The tutoring tables show both rates on [Adani page 2](adani-l40s.pdf#page=2), [C-DAC page 3](cdac-a100.pdf#page=3) and [Intel page 4](intel-b70.pdf#page=4).
The workloads differ in prompt length, output length and history settings.

## How to check a C-DAC result

The [C-DAC run ledger](cdac-runs.csv) contains 96 rows, one per measured load or quality sample.
Filter by date, source and client or worker count.
The source is the result file stem or the directory that contains the playback summary.
The December run directory is `cdac-20261215-r1`.
The November directory is `cdac-20261105-1458`.
The October dates come from the original measurement files, which predate the saved report.

- Match the Gemma profile to the server settings on page 4.
  The GPU column gives the physical card IDs on cn14.
- Read `rate` with `rate_unit` and `rate_scope`.
  The tutoring column `median_output_tok_s_per_stream` and speech column `p5_stream_speed` describe individual streams.
- Use `within_target` for the number of requests that met the workload test.
  The ShareGPT client lacked complete timing records.
  Its separate `timing_pass_estimate` uses the first-token time and subsequent token intervals.
  Empty outputs count as completed for speed tests.
- In tutoring tests, `completed` counts requests started during the measurement window that finished before the drain deadline.
  Older summaries only recorded the number of turns finished in the window.
  The December seed column gives the prompt generator seed after adding the client count.
- Rates for speech tokens estimate audio length.
  Playback rates count valid decoded audio.
  The playback target requires an audible start within 1.5 s and no stalls.
  Each trial used the same 12 prompts.
  The two failure index columns count from zero in the [default prompt list](../../bench/tts_texts.py).
- A blank field means the value is unavailable or does not apply.
  Model revision prefixes identify the cached checkpoints.
  The ledger excludes source audio, pages, prompts and generated responses.

### How to reproduce the December changes

Use the benchmark clients and configuration from `18fcab1`.
The run directory on cn14 holds the launch commands, server logs, measurements and local changes.
These changes were limited to the benchmark jobs.

| Test | Observation | Settings for the completed run |
| --- | --- | --- |
| Transcription | One local recording failed to load with `FileNotFoundError` or `soundfile.LibsndfileError`. | Use the shared 300-recording manifest identified on page 10. |
| Tutoring | The client returned `unrecognized arguments: --summary-tokens 800`. | Set `compact_at_tokens` to 14800 and `summary_tokens` to 800 in a copy of the Socratic profile. The run used `summary-option.patch` to expose the second setting on the command line. |
| Gemma on two GPUs | The first attempt produced no tokens during warmup. | The successful launch used `NCCL_P2P_DISABLE=1`, `--disable-custom-all-reduce`, `--tensor-parallel-size 2` and `--distributed-executor-backend mp`. |
| Speech playback | The default streaming trials produced no valid audio. | For rows marked `off` in `tf32_decoder`, set `NVIDIA_TF32_OVERRIDE=0` for the client and disable TF32 in PyTorch for cuDNN and CUDA matrix multiplication. The vLLM server kept its original settings. |

## How to compare the next runs

1. **Fix the workload.**
   Use the same model revision, tokenizer, input manifest, output policy, client count and timing window.
   Keep short prompts and tutoring sessions separate.
   Record GPU assignment, engine version, precision, cache size, startup time and warmup.
2. **Change one setting.**
   Measure the baseline and the change on the same inputs.
   Repeat on fresh servers.
   Show each attempt, including failures, and the first load that missed a target.
3. **Count useful results.**
   Report planned, issued, completed, correct and on-time requests separately.
   Use the same reference set and scoring rules for quality.
   Count failed requests against service targets.
   Distinguish a test that stopped early from a load that the team never tried.
4. **Keep the evidence.**
   Save the command, checksums, request events, driver logs and memory samples with a run ID.
   Keep raw records in approved storage outside Git.
   Record the run ID and source file next to each result.

## What to measure together

| Workload | Speed | Service check | Quality check |
| --- | --- | --- | --- |
| Tutoring | Output tokens/s and on-time turns/min | At least 95% of turns meet both 3 s to first token and 60 ms per output token, with fewer than 1% errors. | Score answers with normal stopping. |
| OCR | Complete pages/s | Require all pages to finish and check p95 against 15 s. | Score regions and whole pages separately, including missing regions. |
| Speech synthesis | Valid output audio seconds per wall second | Measure the share audible within 1.5 s with zero stalls. | Check waveforms and score intelligibility. |
| Transcription | Input audio seconds per wall second | Check p95 against 2 s and count late clips. | Pool word and character edits and count correct entities by language. |

The [project targets](../../config/spec.yaml) and [speech playback method](../../TTS-BENCHMARK.md) define different checks for synthesis speed and listening experience.
A historical summary can support only the checks for which it retains measurements.
