# Compare TTS waveform serving

The waveform benchmark uses independent, closed-loop clients.
It measures time from text submission until the client has decoded audio samples in memory.
HF clients queue for one warm checkpoint instance.
The vLLM client submits tokenized prompts to an OpenAI-compatible completions endpoint and decodes returned speech-token IDs with the checkpoint's SNAC quantizer and Vocos decoder.
This measures local client-side decoding and loopback HTTP when the speech server is on the same machine.

## Run a matched comparison

Use the TTS environment, the same cached Indic-Speak checkpoint, and a new directory per configuration.
The default corpus contains 12 tutoring prompts in Hindi, English, and Kannada, including one Hindi-English prompt.
For a larger corpus pass a TSV of language, speaker, and text using `--texts`.
The seed stays fixed for each prompt across levels and repeats.

```bash
source scripts/env.sh
export "${GPU_VISIBLE_ENV}=0"
"$VENVS/tts/bin/python" -m bench.workloads.tts.waveform --engine hf --device "$GPU_BACKEND" \
  --gpu 0 --users 1 2 --out results/tts-hf
```

Start the speech LM on the assigned device and verify its served name and token-ID streaming support.
Set `--base-url` to its completions API prefix.
Select `--decoder-device cpu` for host decoding, or select the server accelerator for colocated decoding.
Record the server launch arguments, version, LM precision, device assignment, and CPU allocation with the result.

```bash
"$VENVS/tts/bin/python" -m bench.workloads.tts.waveform --engine vllm --served-model indic-speak \
  --base-url http://127.0.0.1:8004/v1 --gpu 0 --decoder-device cpu \
  --users 1 2 4 8 --out results/tts-whole
"$VENVS/tts/bin/python" -m bench.workloads.tts.waveform --engine vllm --served-model indic-speak \
  --base-url http://127.0.0.1:8004/v1 --gpu 0 --decoder-device cpu \
  --users 1 2 4 8 --flush-frames 4 --lookahead-frames 8 --out results/tts-stream
"$VENVS/asr/bin/python" -m bench.workloads.tts.intelligibility results/tts-whole results/tts-stream \
  --device cpu --out results/tts-quality
```

## Read the measurements

Each request records the first decoded audio sample, end-to-end latency, audio duration, delivery speed, playback stalls, and the WAV file.
Each completed level records aggregate audio seconds delivered per wall second and the fraction of requests meeting the configured speed margin.
Buffered synthesis makes the whole utterance available at once.
For incremental decoding the client retains right context, flushes the final samples, and checks the delivered prefix against a full decode of the same tokens to within one PCM16 step.
Playback starts after 250 ms of decoded audio by default.
A positive stall duration means delivered audio ran out after playback started.
The after-start speed measures the remaining audio divided by the time from first audio until completion.

Count resets, incomplete streams, invalid output, and truncated generations as failures.
Keep the device journal and raw requests even when a level ends before its summary is written.
Compute intelligibility WER and CER from the saved audio with one fixed ASR checkpoint.
Report language counts, distinct prompts, and repeated seeds.
Use listening samples to judge pronunciation, speaker identity, and naturalness.

## Measure audible delivery and usable capacity

The default smoke test preserves the twelve tutoring prompts and their original seeds.
Use `--manifest config/tts/seed1004-regression.jsonl --warmup-first --repeats 1` to reproduce the original five-prompt order and warmup.
Use `--manifest config/tts/tutoring-challenge.jsonl` for examples with annotated names, units, quantities and code-switching.
The JSONL manifest carries the prompt ID, seed, language, speaker, text, and optional ordered entities with accepted spoken aliases.
The ASR scorer reports correct entities over annotated entities, alongside WER and CER.
An unannotated set has no entity score.

For the larger Indian-language evaluation, download the pinned evaluation parquet and select a pilot once.
Only manifest preparation requires PyArrow.
The pilot rotates through use cases and text-length groups in the full-band track and interleaves 40 Hindi, 40 English, and 40 Kannada prompts.
Keep generated datasets and WAVs under the ignored results directory.
[Source and evaluation terms](https://huggingface.co/datasets/sarvamai/tts-general-benchmark)

```bash
mkdir -p results/tts-pilot
curl -fL https://huggingface.co/datasets/sarvamai/tts-general-benchmark/resolve/c68a26f375d4b2ef310017310ef81405ca7695b0/data/train-00000-of-00001.parquet -o results/tts-pilot/source.parquet
python3 -m bench.workloads.tts.manifest results/tts-pilot/source.parquet results/tts-pilot/manifest.jsonl
```

For each server configuration, pass the same manifest and `--users 1 --repeats 1` to the waveform runner.
Alternate precision order across fresh server starts.
Record model and runtime revisions, effective weight kernel, activations, KV cache format, decoder device, and cache settings with the server log.
A separate warmup text keeps the first measured prompt fresh.
Use the closed-loop sweep to test concurrent clients.
For a fixed arrival schedule add, for example, `--arrival-rate 0.5 --users 4` to schedule a request every two seconds with up to four active clients.
Scheduled latency includes time waiting for a free client.
Inspect the planned, issued, completed, and usable counts when a run stops early.

Each chunk trace records seconds since submission and the number of new PCM samples.
The runner simulates playback at 100, 250, and 500 ms initial buffers plus the configured buffer.
It records the first audible frame, number of stalls, longest stall, and total stall time.
The onset detector uses a 20 ms frame at or above −40 dBFS RMS.
Noise can trigger this detector, so check flagged WAVs when interpreting audible onset.
The default usable-throughput metric counts completed utterances that become audible within 1.5 seconds of scheduled arrival and play without stalls.
Set these budgets before running with `--audible-budget-s` and `--stall-budget-s`.
A separate fraction records the 1.2× playback-speed margin.
Token counts and stop reasons come from the vLLM stream, including partial failures.
HF returns a waveform and leaves unavailable token fields null.

## Compare matched prompts and collect listening votes

```bash
python3 -m bench.workloads.tts.compare --pair results/ref-1 results/candidate-1 \
  --pair results/ref-2 results/candidate-2 --out results/listening
```

Pass waveform run directories in corresponding restart order.
The report pairs prompt ID, seed, client count and repeat.
It shows the number attempted on each side, the number valid on both, end-to-end latency differences, and candidate/reference duration ratios by language.
The distribution-free 95% median intervals use distinct prompts after combining repeated measurements for each prompt.
Fewer than six distinct matched prompts produce no finite interval.
Intervals describe the recovered prompt sample and exclude variation across unseen server restarts.
An aborted cohort cannot establish a language ranking or capacity.
Give each native listener a separate copy of the listeners folder.
Ask which rendition sounds more natural for the displayed text, allow a tie, and record defects such as an incorrect number, pronunciation error, repetition or unnatural pause.
Only the analyst uses private-key.json.
Run `python3 -m bench.workloads.tts.votes results/listening/private-key.json listener-1.csv listener-2.csv` to tally preferences and ties by language and selection group.
Report random pairs separately from duration outliers.
For calibration of the ASR judge, an optional separate reference track can use human recordings and transcripts from the Hindi and Kannada test splits of IndicVoices-R.
Record access terms, source IDs, and any overlap with model training data.
[VoiceArena listening methodology](https://voicearena.com/tts-methodology) · [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r)

## Benchmark references and comparability

| Reference | What this runner measures | What an external comparison requires |
| --- | --- | --- |
| VoiceArena | Blinded same-text preferences, first decoded audio, and estimated audible playback onset | VoiceArena times the first arriving audio plus leading silence. Our playback measure includes the client buffer. Publish the timing boundary, endpoint location, request counts, and listener procedure with each result. [Methodology](https://voicearena.com/tts-methodology) |
| MLPerf Inference | Closed-loop and scheduled arrivals, queue-inclusive latency, and throughput at a declared service target | MLPerf submissions use LoadGen and workload-specific accuracy, latency, and duration rules. Describe these TTS runs as application benchmarks. [Submission guide](https://docs.mlcommons.org/inference/submission/) |
| ITU-T P.808 | Native-listener A/B ballots with randomized sides | A formal crowdsourced speech-quality study also needs listener qualification, training, environment checks, reliability checks, and a defined rating scale. Publish the listener count and screening procedure before interpreting scores. [Recommendation](https://www.itu.int/rec/T-REC-P.808-202106-I/en) |
| TTSDS2 | ASR word and character errors, annotated entities, playback, and duration | A reference-speech quality evaluation would add prosody and speaker measures with matched real recordings and language coverage. [TTSDS2 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/31888563b194f9bb33ce1aebc7e1551c-Abstract-Conference.html) |

### Track attempts, coverage, and buffer sensitivity

New runs store a UUID, a copy of the ordered workload, and its SHA-256 digest in the run directory.
For fixed-rate or Poisson offered traffic, record the rate, client limit, and arrival seed.
For example, add `--arrival-rate 0.5 --arrival-pattern poisson --arrival-seed 1004`.
Poisson requests use independent exponential gaps from the level start.
Holding the seed fixed gives both systems the same offered schedule.
Each issued request records its scheduled offset and queue delay.
The default remains closed-loop when a rate is omitted.

```bash
python3 -m bench.workloads.tts.coverage results/tts-pilot/manifest.jsonl \
  results/ref-1 results/candidate-1 > results/tts-pilot/coverage.json
```

Use one ordered manifest per audit.
For archived pilots without a recorded digest, the audit checks the issued IDs, text, language, speaker, and seed against the supplied manifest.
It cannot verify unissued historical rows.
Coverage counts distinct prompts across starts by language and use case.
The buffer table gives on-time, within-stall-budget, and jointly usable counts among measured completed streams.
End-to-end real-time factor divides elapsed request time by generated audio duration, so smaller is faster.
Report issued and planned counts alongside these completion-conditioned metrics.

If failures repeatedly stop the pilot early, rotate the input order between matched restarts using `python3 -m bench.workloads.tts.manifest --start-block N`.
Both precisions in a restart pair must receive the same rotated manifest.
Rotation keeps prompt IDs and seeds and preserves the interleaved language blocks.
Keep the original order for reproducing a failure.
New completed requests also record leading silence in the saved waveform, end-to-end real-time factor, and input characters per elapsed second.
Character counts use Python Unicode code points and include spaces.
Compare character rates within a language and document whether the endpoint streams.
