# Inference benchmark reports

15 December 2026

Use the PDF for review and the Markdown for edits.
Each report covers one system.
The workloads, software and number of active GPUs differ across systems.
Use the comparisons within each report to select the next test.

| System | Evidence | Most useful result | Next decision |
| --- | --- | --- | --- |
| [Adani L40S](adani-l40s.pdf) · [Markdown](adani-l40s.md) | Through 3 December, archived | At 16 clients, 395/400 short requests and 0/58 tutoring turns met both timing limits. | Keep two tutoring users as the tested reference until access returns. |
| [C-DAC Airawat A100](cdac-a100.pdf) · [Markdown](cdac-a100.md) | 29 October, three saved summaries | Batch-one transcription processed 8,832 s of audio in 169.9 s. | Rebuild the baseline with the active GPU count and per-request records. |
| [Intel Arc Pro B70](intel-b70.pdf) · [Markdown](intel-b70.md) | Through 11 December, including repeats | One GPU completed the same 200 clips in three launches with identical transcripts and p95 below 2 s. | Test transcription over a longer period and monitor resets. |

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
| Transcription | Input audio seconds per wall second | Check p95 against 2 s and count late clips. | Pool word and character edits and count correct entities by language. |
| Speech synthesis | Valid output audio seconds per wall second | Measure the share audible within 1.5 s with zero stalls. | Check waveforms and score intelligibility. |
| OCR | Complete pages/s | Require all pages to finish and check p95 against 15 s. | Score regions and whole pages separately, including missing regions. |

The [project targets](../../config/spec.yaml) and [speech playback method](../../TTS-BENCHMARK.md) define different checks for synthesis speed and listening experience.
A historical summary can support only the checks for which it retains measurements.
