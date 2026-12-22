# Reproduce the C-DAC measurements

The [report](cdac-a100.pdf) gives the service limits and the results.
Use the [trial ledger](data/cdac-tuning.csv) to find a run by `trial` and `load`.
Each row is one measured load.
For a server that did not start, see the failure table below.
A time limit does not certify answer quality.

## Evidence on cn14

The 16 December 2026 run directory is `~/proximal-benchmarking/results/cn14-sweep-20261216-V5gmmhsD` under the benchmark account.
Keep the directory private.
It includes per-request data and generated material.

| Evidence | What to check |
| --- | --- |
| `<trial>.cmd` and `<trial>.exit` | Launch time in UTC, client command and process exit code. A zero exit code alone does not establish that the service met its limits. |
| `<server>.cmd`, `<server>.log` and `<server>.check.json` when present | Actual server flags, startup, cache size and the arithmetic check. GPU selection and CPU affinity come from `base.sh`. |
| `<trial>.json` or `<trial>/summary.json` | Measurements by client count or worker count. The same trial can appear more than once in the ledger. |
| `gpu.csv` and `mix-samples.csv` | One-second NVIDIA samples for the run and the common interval of the three-service test. |
| `methods.tgz` | Private snapshot of the runner, options, client source, model configuration, counters, command records, quality totals and checksums. It excludes model weights and evaluation examples. |
| `evidence.py`, `summarize.py`, `quality.py` and `matched-pages.py` | Recompute aggregate outcomes from the original run directory. The private request logs must still be present. |

Use a new private directory for each replay.
Do not run the clients from the original results directory.
The following example uses the cached environment on cn14.
The archive contains the run-specific copies of the clients.
These expose `--summary-tokens`, additional ASR batch sizes and `SPEECH_TEMP`.
The project defaults are unchanged.

```bash
umask 077
root="$HOME/proximal-benchmarking/results/cn14-sweep-20261216-V5gmmhsD"
run=$(mktemp -d "$HOME/proximal-benchmarking/results/cn14-replay-XXXXXXXX")
cd "$run" || exit 1
tar -xzf "$root/methods.tgz"
sha256sum --check --quiet checksums.sha256
nvidia-smi
```

The examples use fresh labels so they cannot append to the saved commands.
Run one example at a time in that directory.
The launch functions check GPU memory before use.
Reserve the cards first.
The `base.sh` helper sets PCI bus order and pins the current shell, so run it in a child Bash process.
GPU 0 uses CPU IDs 0–31 and 64–95.
GPU 1 uses 32–47 and 96–111.
GPU 2 uses 48–63 and 112–127.
The paired server uses the union of the last two sets.

## Language models

```bash
bash L.sh 0 replay1 base 512 32 12,13 150 11
HLOAD=4,5 HSEC=110 CHAT="32 40" bash L.sh 1,2 replay2 base 512 48 16,20,24,28 70 7
bash L.sh 0 replay3 spec 512 32 12 65 7
```

After the GPU IDs and label, the arguments are the mode, tokens per scheduler step, sequence limit, client counts, seconds per load and base prompt seed.
The paired run sets `NCCL_P2P_DISABLE=1`, uses the multiprocessing backend and disables custom all-reduce.
The speculative run uses prompt lookup with two to five matching tokens and at most three proposed tokens.
The model is the same quantization-aware W4A16 checkpoint throughout.

- The tutoring client warms each session for one turn and allows 120 s for outstanding turns to finish.
  The prompt seed in the ledger already includes the client count.
  The client weights output by the fraction of generation time within the measurement window.
  A turn contributes to the latency counts if it started inside that window.
- The short client uses a 2,560-token instruction, 192 new input tokens, 128 forced output tokens and a simulated 256-token summary at 3,328 tokens.
  To reproduce the 4,096-token variant, copy the `tutor` command from `lt.extend` into a fresh `<label>.extend` file with a new output name.
  The long client uses 12,000, 1,000, 1,000 and 800 tokens respectively, with a threshold of 14,800.
- ShareGPT uses the cleaned V3 split, seed 0, prompts up to 1,024 tokens and combined lengths up to 2,048.
  The client forces output length and uses 16 warmup requests.
  We reconstruct time per token from the recorded inter-token gaps.
  The count of blank responses is an additional warning about output quality.
- Both latency limits must hold on the same request for at least 95% of requests.
  Check p95 first token at 3 s and p95 time per output token at 60 ms.
  The configured error budget is below 1%.
  Our selection also excludes preempted tutoring loads and incomplete ShareGPT runs.

| Startup | Observed output | Handling |
| --- | --- | --- |
| `lp` | `No available shared memory broadcast block found in 60 seconds` | The first launch omitted the two communication options. The corrected `dual` server started. |
| `lk8` | `type fp8e4nv not supported in this architecture` | The FP8 E4M3 cache failed during compilation. |
| `le5` | `fp8_e5m2 kv-cache is not supported with fp8 checkpoints.` | vLLM rejected the alternative cache during initialization. This is the runtime message for the W4A16 checkpoint. |

## Document recognition

```bash
bash -c '
  source base.sh 2
  export TRITON_CACHE_DIR="$PWD/cache/triton-fla"
  export PYTHONPATH="$1/conv-env:$1/fla-env"
  ocr replay4 160 16 4 8
' _ "$root"
```

The arguments after the label are the token cap per crop, maximum crops per recognition batch, worker count and passes.
Each worker has a model replica.
The 20 images are listed in `page_ids.txt`.
The list has SHA-256 `7ee3db33a960f0f39a6e16d4ce6846e69a8a5d550152de10d21c402aacc82c44`.
For the original kernels, omit the two kernel directories from `PYTHONPATH`.
For FLA alone, use only `fla-env`.
The combined path used `fla-core` and `flash-linear-attention` 0.6.1 with `causal-conv1d` 1.7.0.
The benchmark counts all planned pages and requires p95 at or below 15 s.
A region needs a one-to-one match with intersection over union of at least 0.50.
The scorer counts missed characters as deletions.
It excludes unpaired predicted boxes.
Read the whole-page scores separately.

## Speech synthesis

```bash
bash -c '
  source extras.sh
  source base.sh 1
  speechserver replay5 18429 7 32 --no-enable-prefix-caching
  wave replay6 16 8 0.50 4 0.8 1 8
'
bash score.sh replayjudge replay6
```

The waveform arguments after the label are clients, frames per flush, buffer in seconds, passes, temperature, decoder GPU and lookahead frames.
For the placement comparison use a server with prefix caching enabled.
Use 12 clients, two passes and temperature 0.6.
Keep generation on GPU 1 and compare decoder GPUs 1 and 2.
Use an idle decoder GPU before starting a split run.
The precision wrapper sets `NVIDIA_TF32_OVERRIDE=0` for the client and disables TF32 for cuDNN and CUDA matrix multiplication.

The client repeats the same 12 prompts and their seeds, starting at 1000.
Valid waveforms must pass the PCM16 comparison.
The timing check counts planned requests, including those skipped after a stop.
Each must start audibly within 1.5 s, avoid stalls and sustain 1.2× playback.
For a single chunk the client uses whole-clip speed.
A second speech model transcribes only valid audio for the word error calculation.
This does not measure speaker similarity or naturalness.

## Speech recognition

```bash
bash -c '
  source base.sh 1
  asr replay7 200 8 5 bfloat16 0 20
  asr replay8 200 20 5 bfloat16 0 20
'
bash -c 'source base.sh 2; asr replay9 1788 44 80 bfloat16 5 44'
```

The arguments after the label are requests, batch cap, wait in milliseconds, dtype, shuffle seed and clients.
A batch starts when it fills or the timer expires.
The client keeps at most one request outstanding per user.
It validates a warmup against a direct transcription.
All measured requests must return and p95 must be at or below 2 s.
The input set contains 298 eligible ReadNet and FLEURS recordings.
Longer trials repeat a shuffled set.
Use [the language counts](data/cdac-asr-languages.csv) to separate changes in the sample from changes in accuracy.
The `p` trials used the experimental in-memory client under `packed/`.
The `ac` controls used the standard feature path.

## Three concurrent services

The [GPU samples](data/cdac-gpu.csv) cover a common interval within the three timed tests.
The raw monitor ran once per second.
It used the following command.

```bash
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.current.sm --format=csv,nounits -l 1
```

| GPU | Workload | Settings |
| --- | --- | --- |
| 0 | Short tutoring | 13 clients, 300 s, 4,096-token compaction threshold, 256-token simulated summary, base seed 17. |
| 1 | OCR | Four workers, 16 crops, 160-token limit and eight passes over 20 pages. |
| 2 | ASR | 44 clients, batch cap 44, 80 ms timer, BF16, 6,854 requests and shuffle seed 6. |

The server ran the arithmetic check before starting the three clients.
The clients warmed up separately.
The monitor used the latest of the OCR and ASR measurement starts and the first timed tutoring request.
It stopped at the earliest client end, with a 12 s allowance at the end of the tutoring window for staggered requests.
The export also trims one second from each end.
The file uses elapsed seconds and contains no device serial numbers.
Each service rate uses its own full measurement window.
The timing evidence does not support adding the three rates.

## Bodhan quality evaluation

The [Bodhan scores](data/cdac-bodhan.csv) use the evaluator from [PR #4](https://github.com/Proximal-Cloud/proximal-benchmarking/pull/4) at `f5ec619`.
Access to the pinned datasets is required.
The token stays in the private Hugging Face login cache.
Only aggregate edit counts and rates appear in the report files.

| Trial | Dataset and revision | Evaluation |
| --- | --- | --- |
| `bs500` | `bodhan-ai/asr-eval-500` at `02bce42859841fd8e5a4ed97c962b16f6d969b4e` | FP16 long-form transcription on GPU 1 with supplied language codes and three shards. |
| `bo-full` | `bodhan-ai/indic-ocr-sample-data` at `8e0908e305650cb94dee3d0f8f987a66dab5349b` | Full Markdown on GPU 0 with the checkpoint decoder, cap 128, batch eight and four shards. |
| `baseline99` | Same OCR revision | Extract the same 99 IDs from the complete run. |
| `original99` | Same OCR revision | Original processor on GPU 0, cap 128, batch eight. |
| `cap99` | Same OCR revision | Checkpoint decoder on GPU 1, cap 160, batch 16. |
| `cap-full` | Same OCR revision | All 1,050 images, cap 160, batch 16, checkpoint decoder, four shards per A100. |
| `tuned99` | Same OCR revision | Same 99 IDs extracted from `cap-full`. |
| `base951`, `tuned951` | Same OCR revision | Remaining 951 IDs from each full run after excluding the 99 comparison images. |

The sharding wrapper uses the same predictor and scorer for each item.
The merge requires each expected ID exactly once.
Use `group_by=all` for a pooled result.
The source, language and source-language rows describe overlapping views of the same items.
The 99-page sample takes three images per source and language folder in SHA-256 order of their relative paths.
The paired comparison requires equal reference lengths and identical IDs.
The report excludes those 99 images when it checks for improvement on the remaining 951.

To reproduce the quality runs with the existing access on cn14, use the new private directory created above.
The two pointer files contain snapshot paths.
The kernel directories contain the compiled extensions used by the run.
These examples reuse the original output names in an empty output directory.

```bash
cp "$root/source-asr" "$root/full-ocr" ./
ln -s "$root/fla-env" fla-env
ln -s "$root/conv-env" conv-env
cp "$root/conv-ok" ./
bash quality-run.sh 1 asr bs500 3
bash quality-run.sh 0 ocr bo-full 4
bash check-decoder.sh 0 ocr original99 4
bash check-cap.sh 1 ocr cap99 4
mkdir -m 700 cap-full
for card in 0 1 2; do
  bash cap-worker.sh "$card" &
done
wait
source environment.sh
model=(/data/hf/hub/models--bodhan-ai--indic-ocr/snapshots/cd50d30*)
"$PY" bench/cap_split.py ocr "${model[0]}" "$(cat full-ocr)" cap-full 12 merge
python3 matched-pages.py > paired.json
```

## Decoder trials on the same Bodhan inputs

Use the [decoder ledger](data/cdac-decoding.csv) with pages 7 and 12.
The models, datasets, references and scoring rules match the Bodhan runs above.
These are offline measurements.
The earlier serving numbers use different inputs and settings.

### OCR output length and repeated text

The 99 pilot pages use the same path hashes as `cap99`.
For each limit, four processes on one A100 used the checkpoint decoder,
a crop batch of 16, a minimum side of 256 pixels, FP32 layout and BF16 recognition.
We enabled FLA and causal convolution.
Only `max_new_tokens` changed between the three settings.
We checked that the 160-token pilot reproduced every stored word and character edit count from `cap-full`.
We ran the 512-token setting on the other 951 pages with four processes per A100 on three cards.
The combined 512-token result uses all 1,050 unique IDs once.
We scored complete Markdown after Unicode and whitespace normalization.
Case, punctuation, page order and empty results affect the score.

The 512-token setting reduced the edit count on 260 printed pages and increased it on 12.
On handwriting it helped ten pages and hurt three.
Those three pages reached the new limit without an end marker.
Their 1,856 extra edits outweighed the 384 edits saved on the other handwritten pages.
The recommendation to use separate limits assumes the input type is known.
We did not benchmark an automatic classifier.

- `no_eos` counts crops with no end-of-sequence token in the generated IDs.
  `pages_no_eos` counts pages with at least one such crop.
  This can indicate truncated text or a model that repeats itself.
- The 17 `outliers` are the union of pages above 100% character error and the six largest character edit counts at 160 tokens.
  We inspected these examples to investigate repeated output.
  This selected set cannot estimate how common the problem is.
- The experimental `guard` changes only blocks labelled `Placeholder-text`.
  It looks for eight or more consecutive copies of a unit of one to 16 characters.
  If the run spans at least 64 characters, it keeps two copies.
  We rebuilt the page with the checkpoint's Markdown code and the same reading order.
  We verified that rebuilding without this change reproduced the saved Markdown exactly.
  The filter uses no references.
  It can shorten a real form field, so the unfiltered score remains the main result.
- `other` excludes the 99 pilot pages.
  `unseen` also excludes the 17 pages inspected for repetitions, with overlaps counted once.
  This separates the check on the output limit from the check on the filter.

### Speech decoding

We selected all 32 MUCS recordings and the first 12 recordings from each other source in SHA-256 order of item ID.
The pilot gives extra weight to MUCS.
Use the full 500 clips for the overall word error rate.

All variants use FP16, supplied languages and the checkpoint's long-form repetition checks.
We mapped `gom` to `kok`, normalized Unicode, removed punctuation, converted to lowercase and collapsed whitespace.
The character score includes spaces.
The native decoder prefers 25-second segments and limits each segment to 30 seconds.
`beam` keeps three candidate transcriptions at each step with `num_beams=3`.
`mixed` enables the checkpoint's mixed writing mode.
`short` changes the first split to a 16-second target and 20-second limit.
Each variant ran on the same 80 clips, in that order starting with native, with three processes on GPU 2.
The 80 native scores matched the original `bs500` item counts.
We tested beam search on the remaining 420 clips using three processes per A100.
The full comparison uses the original native counts and the combined beam runs.

`ref_latin` and `hyp_latin` count normalized words made entirely of ASCII letters in references and outputs.
If the output has none, each such reference word needs at least one edit.
This gives a lower bound on exact word mismatches.
It cannot tell whether a speaker's word was transcribed correctly in a different script.

### Read and reproduce the decoder ledger

Each row combines edit counts before division.
Use `group=all` for the pooled score.
Source and source/language groups overlap.
`better`, `worse`, `equal` and `edit_delta` use character edits for OCR and word edits for speech.
A negative delta means fewer edits.
OCR comparisons use 160 tokens as the baseline.
Filter rows compare with the unfiltered output at the same limit.
Speech comparisons use native decoding.

`mean_s` and `p95_s` measure individual local calls, including first calls after loading the model.
The p95 uses the nearest rank.
The fixed speech test order can affect timings.
Empty cells indicate that the measure was unavailable or did not apply.
The filter replay has no inference time.
These times exclude client queues and network overhead.

After the quality runs above, use the same private replay directory on cn14.
The additional scripts are in `diagnosis/methods.tgz` under the original run directory.
They save predictions locally with restricted permissions.
Only the aggregate JSON is suitable for the ledger.

```bash
umask 077
mkdir -m 700 diagnosis
tar -xzf "$root/diagnosis/methods.tgz"
sha256sum --check --quiet diagnosis/methods.sha256
bash diagnosis/run.sh 0 ocr base 4 160,0,256
bash diagnosis/run.sh 1 ocr long 4 320,0,256
bash diagnosis/run.sh 0 ocr max 4 512,0,256
bash diagnosis/run.sh 1 ocr outliers 4 160,0,256
bash diagnosis/run.sh 2 asr speech 3 native,beam,mixed,short
mkdir -m 700 diagnosis/remaining diagnosis/remaining-voice
for gpu in 0 1 2; do
  bash diagnosis/card.sh "$gpu" ocr remaining 12 512,0,256 &
done
wait
for gpu in 0 1 2; do
  bash diagnosis/voice.sh "$gpu" asr remaining-voice 9 beam &
done
wait
source environment.sh
model=(/data/hf/hub/models--bodhan-ai--indic-ocr/snapshots/cd50d30*)
PYTHONPATH="${model[0]}:$PWD/bench" "$PY" bench/decoder_metrics.py ocr asr > diagnosis/metrics.json
```

The OCR arguments after the worker count are the token limit, the disabled n-gram restriction and the minimum side.
The commands replay the same settings in sequence.
The original pilot ran different jobs on separate GPUs at the same time.

## Interpretation of the ledgers

- `rate` always covers the entire deployment during one trial.
  `on_time_rate` counts only work delivered within the relevant time limit.
  `median_per_stream` is tokens/s for tutoring and a real-time multiplier for speech.
- `p95_first_s` means first token for language models and audible start for speech.
  `p95_total_s` is elapsed time to the end of a request.
  The p95 queue and service times can come from different requests.
  Do not add them.
- `timing_pass` applies to latency, completion and the workload-specific checks above.
  No absolute business threshold for word or character error was supplied.
  Compare edit rates only on matched references.
  An empty field is unavailable or inapplicable.
- `mean_gpu_busy_pct` is the sampled fraction of time a GPU ran one or more kernels.
  It does not measure arithmetic capacity.
  The ledger averages busy time and power over the sampled GPUs and uses the largest memory peak.
  In split speech trials the waveform client sampled only the decoder GPU.
  `kv` and `cache_hits` are fractions, while `wer_pct` and `cer_pct` are percentages.

## Trial names and coverage

Use the `gpu_ids`, `load`, `temperature`, `batch_cap` and `wait_ms` columns to resolve the exact variant.
The labels below identify the comparisons.

| Trial family | Comparison |
| --- | --- |
| `l0s`, `l0h`, `ls1-s`, `ls1c*` | One-GPU tutoring, before and after changing scheduler limits and the history threshold. |
| `lsp-s`, `lt-s`, `lt4k` | Prompt lookup and longer single-GPU confirmations. |
| `dual-s`, `dual-h`, `dual-repeat`, `dual-edge`, `dual-long-*`, `dual-chat*` | Two-GPU short and long lessons, boundary checks and ShareGPT. |
| `o*`, `ob*`, `of*`, `oc*` | OCR with the original kernels, a matched control, FLA alone and FLA with causal convolution. All timed OCR rows used the checkpoint decoder. |
| `t0*` through `t6*`, `d*g1`, `d*g2` | Fresh speech servers and local or separate waveform decoding. The d-series uses the t1 generator. Servers B through G in the report correspond to t1 through t6. |
| `a08`, `am*`, `aw*` | Original 200 clips and matched ASR controls. |
| `a16` through `a32`, `af*`, `ar*`, `av*` | Precision and batch tests with different shuffle seeds. |
| `p*`, `ac*`, `ax*`, `ay*`, `az*` | In-memory ASR, matched control and longer repeats with seeds 4 and 5. |
| `mix-*` | Concurrent services on the same host. Each client has its own timing window. |

The numeric counters for `lsp-s` increased by 1,157 draft attempts, 3,346 proposed tokens and 1,537 accepted tokens.
They include the warmup.
The 32 addition questions used normal stopping and ran before the counters were read.
The memory, power and busy columns are per card, except that peak memory is the highest observed on any sampled card.

The [original ledger](data/cdac-runs.csv) preserves all 96 earlier observations.
Use `sustained16`, `sustained32` and `sustained64` for the single-card ShareGPT results on page 2.
Use `pair32` and `pair64` for Pair A.
The new ledger contains Pair B.
