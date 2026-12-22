# Inference benchmark reports

17 December 2026

## Compare the three systems

Start with the [12-page comparison PDF](comparison/hardware-comparison.pdf) or its [Markdown version](comparison/README.md).
The [decision table on page 12](comparison/hardware-comparison.pdf#page=12) summarizes the strongest tested configurations for LLM, OCR, TTS and ASR.
Pages 5, 6 and 10 identify which quality scores use common inputs.
The individual reports below provide the detailed measurements.

The [Intel serving ledger](intel-b70/data/intel-serving.csv) adds the 140-trial B70 sweep to the evidence in the original Intel report.
Its 190 rows cover individual loads and interrupted trials.
The [B70 guide](../hardware/intel-b70/README.md) describes the optional profiles used for the follow-up.

- Use `trial` and `clients_or_workers` to find a load.
  Trial 8 completed two loads before a reset.
  The comparison excludes the whole trial from capacity estimates.
  A blank cell means the measure was unavailable or did not apply.
- `aggregate_per_s` covers all active clients and cards.
  The `unit` column identifies the work counted per second.
  The LLM column `median_stream_tok_s` covers one stream after its first token.
  `p95_definition` identifies the timed part of the request.
- `joint` counts requests meeting all timing conditions for tutoring or speech synthesis.
  `on_time` counts OCR pages within 15 seconds.
  `asr_over_2s` counts upload responses above two seconds using each recorded end-to-end time.
  A passing p95 can include late responses.
- `tts_scored`, `tts_word_edits` and `tts_words` cover 101 valid recordings from nine B70 confirmation runs.
  Compute the word error rate by dividing the sum of edits by the sum of reference words.
  These are a subset of the measured outputs.

The [Bodhan evaluation](bodhan/README.md) covers transcription and page recognition quality on Intel.

## Individual reports and glossary

Use the [benchmark glossary](../reference/glossary.md) to look up a term or see how an optimization changed a measured result.
The [PDF](../reference/glossary.pdf) has a clickable A–Z index.
Open the [interactive guide](../reference/glossary.html) locally to search by setting or calculate the timing of a tutoring turn.
The glossary includes the Intel follow-up tests from 16 December 2026.

Each report has a clickable table of contents on the first page.
Select a topic to open that page.
Use the footer to switch between LLM, OCR, TTS and ASR or return to the contents.

| System | Evidence | Key finding | Operational context |
| --- | --- | --- | --- |
| [Adani L40S](adani-l40s/adani-l40s.pdf) · [Markdown](adani-l40s/README.md) | Through 3 December 2026 | On one L40S, graph execution raised aggregate Gemma throughput from 103.3 to 237.4 output tokens/s on 32 short requests. | At two clients, batching increased transcription throughput by 56% while word error held at 14.81%. |
| [C-DAC Airawat A100](cdac-a100/cdac-a100.pdf) · [Markdown](cdac-a100/README.md) | Through 16 December 2026 on cn14 | Two A100s served 24 short tutoring sessions at 390.6 output tokens/s in total. Median stream speed was 18.2 tokens/s. | The separate Bodhan evaluation covered 500 speech clips and 1,050 unique page images. |
| [Intel Arc Pro B70](intel-b70/intel-b70.pdf) · [Markdown](intel-b70/README.md) | Through 15 December 2026 | Four GPUs raised Gemma throughput by 46% over two at 128 clients. The peak was 697.7 output tokens/s at 512 clients. | At peak throughput, p95 time to first token reached 132.69 s. Resets on all four cards limited sustained service. |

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

The tutoring tables show both rates on [Adani page 2](adani-l40s/adani-l40s.pdf#page=2), [C-DAC page 3](cdac-a100/cdac-a100.pdf#page=3) and [Intel page 5](intel-b70/intel-b70.pdf#page=5).
The workloads differ in prompt length, output length and history settings.

## How to check an Intel result

The [Intel run ledger](intel-b70/data/intel-runs.csv) contains 63 rows grouped by workload.
Use `measurement_date` and `source` to identify a run.
The 15 December sources are relative to `intel-close-20261215-r1`.
The speech quality check used saved recordings, so its date refers to scoring.

- Read `planned` as the number targeted for fixed workloads and the number issued for timed tutoring runs.
  An interrupted trial can include work that never started.
  Blank cells indicate unavailable or inapplicable measurements.
- Compare `total_rate` within a workload and unit.
  The tutoring stream column measures the median rate after the first token.
  For TTS, `p95_first_s` measures the delay until speech was audible.
  Decoder rows measure calls on re-encoded recordings and exclude generation.
- The OCR comparisons reuse the same ten pages per language.
  The Bodhan print score combines the 66 sampled pages with 100 distinct additional pages.
  It excludes the 17 repeated scores.
  The TTS scoring rows summarize recordings from the playback rows.
  Do not add the counts across these comparisons.
- The two-client FP16 batch-one comparison includes all six 200-clip trials without concurrent OCR.
  Five passed.
  The separate mixed workload and the 894-clip trial have different conditions.

The [telemetry samples](intel-b70/data/intel-telemetry.csv) use the same elapsed time axes as the hardware plots.
Each row represents a device sample, a server or host sample, or a marked event.
The samplers ran independently.
An empty field is not a zero.

| Plot | Time origin | What to look for |
| --- | --- | --- |
| [queue · page 4](intel-b70/intel-b70.pdf#page=4) | Start of the first load | Compute use across four cards stayed high while the number of waiting requests grew. The KV percentage measures the reserved cache pool. |
| [gemma · page 6](intel-b70/intel-b70.pdf#page=6) | First device sample | Device memory rose during startup. Compare it with available host RAM and the reset marker. |
| [reset · page 14](intel-b70/intel-b70.pdf#page=14) | First measured ASR request | After the reset, overall GPU utilization stayed near 100% while compute and memory traffic fell. |
| [windows · page 16](intel-b70/intel-b70.pdf#page=16) | Ten seconds before each card’s reset | Subtract 10 from `seconds` to put each reset at zero as shown in the figure. The four panels show separate events. |

The [OCR plot](intel-b70/intel-b70.pdf#page=8) uses pooled word edits and reference counts in the ledger.
The [playback plot](intel-b70/intel-b70.pdf#page=11) compares p95 gaps with 341 ms of playable audio per chunk.
### How the Intel workstation recorded resets

The monitor used UTC and a separate file prefix in `tag` for each workload.
The following commands started the GPU sampler in the background.

```bash
export TZ=UTC
date -u --iso-8601=seconds > "$tag.start"
stdbuf -oL xpu-smi dump --device=-1 --metrics ALL --interval 1 --date --format=csv,nounits > "$tag.csv" 2>"$tag.smierr" &
smi=$!
```

`--device=-1` selected all four cards.
`--metrics ALL` included the utilization and memory counters.
`--interval 1` requested a sample each second.
`--date` included the date in the timestamp.
`--format=csv,nounits` kept the values numeric, and `stdbuf -oL` flushed each line to disk.
The separate long-prompt test on page 4 selected individual counters instead of `ALL`.

While the workload ran, the monitor used these commands about every two seconds.

```bash
awk -v t="$(date +%s)" '/MemAvailable:/{m=$2}/SwapFree:/{print t,m,$2}' /proc/meminfo >> "$tag.mem"
journalctl -k --utc -o short-iso-precise --since "$(cat "$tag.start")" --no-pager > "$tag.kernel"
```

The monitor stopped its own sampler with `kill "$smi"` on exit.
For the Gemma server, a separate one-second poll of `/metrics` recorded running and waiting requests, KV cache use and preemptions.

| Report field | Source and calculation |
| --- | --- |
| GPU busy and compute | `utilization.gpu` and `utilization.compute` on the affected card. The values can overlap. Do not add them. |
| GPU memory | Divide `memory.used` in MiB by 1,024 for GiB. Divide by `memory.total` in MiB for the fraction used. Each card reported 32,656 MiB. |
| Host GiB | Minimum `MemAvailable` in KiB over the capture divided by 1,048,576. This is available system RAM. |
| Reset time | Match the PCI address in the Xe `Engine reset` message with `pci.bus_id` and align the event with the CSV `Timestamp` in UTC. |

For each GPU in `windows`, the table uses the last device sample before the event.
The chart heading averages `compute_pct` over the ten preceding samples.
The four workloads each have ten samples before the event and five after it.
The 64-client comparison uses the mean of the four-card compute trace in `queue` during the 190.80-second load step.
The two workloads differ, so this comparison cannot isolate the cause of a reset.

## How to check a C-DAC result

The [tuning ledger](cdac-a100/data/cdac-tuning.csv) covers 146 measured loads on 16 December.
Use the trial name and load together to identify a measurement.
The [reproduction guide](cdac-a100/reproduction.md) gives the launch settings, trial names and scoring rules.
See the [Bodhan scores](cdac-a100/data/cdac-bodhan.csv) for the offline evaluation by source and language.
The [decoder trials](cdac-a100/data/cdac-decoding.csv) compare OCR output limits, repeated text in forms and four speech decoding settings on matched inputs.
The [served ASR results](cdac-a100/data/cdac-asr-languages.csv) give the edit counts for a different set of recordings.
The [three-service test](cdac-a100/cdac-a100.pdf#page=13) includes 209 [one-second samples](cdac-a100/data/cdac-gpu.csv) per card.

### Earlier measurements

The [C-DAC run ledger](cdac-a100/data/cdac-runs.csv) contains 96 earlier observations, one per measured load or quality sample.
Filter by date, source and client or worker count.
The source is the result file stem or the directory that contains the playback summary.
The 15 December run directory is `cdac-20261215-r1`.
The November directory is `cdac-20261105-1458`.
The October dates come from the original measurement files, which predate the saved report.

- Match the single-card and Pair A results to the settings on page 4.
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
  The two failure index columns count from zero in the [default prompt list](../../bench/workloads/tts/texts.py).
- A blank field means the value is unavailable or does not apply.
  Model revision prefixes identify the cached checkpoints.
  The ledger excludes source audio, pages, prompts and generated responses.

### How to reproduce the 15 December changes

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

The [project targets](../../config/spec.yaml) and [speech playback method](../workloads/tts.md) define different checks for synthesis speed and listening experience.
A historical summary can support only the checks for which it retains measurements.
