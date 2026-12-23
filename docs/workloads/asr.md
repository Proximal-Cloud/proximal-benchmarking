# Benchmark speech recognition

## Measure served ASR concurrency

Run the following commands in Bash on the accelerator host.
Use the ASR environment and the labeled audio manifest from the input preparation step.
The host needs `aiohttp` in that environment.

```bash
source scripts/env.sh
export "${GPU_VISIBLE_ENV}=0"
"$VENVS/asr/bin/python" -m bench.workloads.asr.served --device "$GPU_BACKEND" --gpu 0 \
  --manifest "$INPUTS/audio/manifest.tsv" --out "results/served-asr-$(date +%Y%m%d-%H%M%S)"
```

The client uploads 16 kHz mono PCM16 WAV files to one warm batch-one worker on loopback.
A golden request must match direct inference before timing starts.
Each level uses the same seeded request sequence.
The sweep stops at the first level with an error or p95 over the ASR latency target in `config/spec.yaml`.
Use `config/served_asr.yaml` or CLI flags to change the load.
For example, `--users 1 2 3 4 --requests 200` also tests the point between two and four clients.
To test paired decoding on Indic-Transcribe-core, add `--backend hf --batch-size 2 --batch-wait-ms 5 --users 2 3 4`.
Each request keeps its own language prompt and audio mask.
The worker starts a singleton when its pairing window expires.
Compare `requests_by_batch_size`, p95 latency, and per-language WER and CER against the batch-one run on the same clips.
Use a new output directory for each repeat.
Inspect `summary.json` for per-language WER and CER, queue time, inference service time, and input audio seconds processed per wall second.
Each line in `requests.jsonl` records one attempt and its transcript or error.
A passing level establishes a latency result on this corpus.
Production sizing also requires an agreed quality threshold, repeat runs, and independent arrivals.

## Score ASR task accuracy

Use the saved HTTP request log to score transcription quality independently of device timing.
The Hindi reference annotations and public dataset exports belong under the ignored results or inputs directory.

## Compare model precision

Use `python -m bench.workloads.asr.served --backend hf --dtype bfloat16` or `--dtype float16` to change the parameter type at load time.
Use the same checkpoint, audio manifest, seed, concurrency, and batch size for the FP32 control and both candidates.
The HF runner accepts batch sizes 1, 2, 4, 8, 10, 12, 14, 16, 20, 24 and 32 with `--batch-size`.
At batch sizes above one, `--batch-wait-ms` limits how long the first request waits for more uploads.
The default `--dtype auto` preserves the checkpoint loader's choice.
The summary records the requested type and the observed floating parameter types.
These fields describe model parameters only.
Compare per-language WER and CER, entity counts, and on-time TSR alongside latency, audio throughput, and sampled device memory.

## Reference entities

Create a version 1 JSON annotation file with fields `language`, `review`, and `clips`.
For each clip, store the SHA-256 of the served WAV as `clip`, the original `reference`, and an ordered `entities` array.
Each entity has a `kind`, its exact reference `text`, zero-based Unicode character offsets `start` and exclusive `end`, and an array of accepted `aliases`.
Include clips with an empty entity array to distinguish reviewed coverage from missing references.
Freeze the labels and approved spellings before comparing predictions.

```bash
python3 -m bench.workloads.asr.entities annotations.json results/example/run > entity-quality.json
```

The local scorer matches whole token sequences in reference order.
It matches each occurrence once, normalizes Unicode and decimal digits, and preserves decimal values and signs.
It gives credit for explicitly listed aliases.
Report the annotation hash, review status, and raw counts with each score.
Entity accuracy pools correct mentions over reference mentions in completed entity-bearing requests.
Clip TSR counts complete entity matches over completed entity-bearing requests.
On-time TSR counts complete matches within the run deadline over all offered entity-bearing requests, including errors.
Rows with no entities contribute only to the coverage count.

## Voice Arena public tests

Prepare the datasets in separate new directories using the ASR environment with `huggingface_hub`, `pyarrow`, `numpy`, and `soundfile`.
The loader pins each dataset revision, converts audio to mono 16 kHz PCM, and records the source ID and WAV hash.
The manifest includes clips up to 30 seconds.
The metadata preserves excluded rows for coverage reporting.

```bash
source scripts/env.sh
for corpus in monsoon entity; do
  "$VENVS/asr/bin/python" -m bench.workloads.asr.voicearena_inputs "$corpus" "$INPUTS/$corpus"
  export "${GPU_VISIBLE_ENV}=0"
  "$VENVS/asr/bin/python" -m bench.workloads.asr.served --device "$GPU_BACKEND" --gpu 0 \
    --manifest "$INPUTS/$corpus/manifest.tsv" --users 1 \
    --requests "$(wc -l < "$INPUTS/$corpus/manifest.tsv")" --out "results/$corpus-run"
done
```

The Hindi manifest uses one accepted spelling for the load client's plain-text reference.
For the public quality result, score against the full lattice with OI-WER.
The English export selects the Indian accent and keeps the original entity annotations.
Use Voice Arena's pinned strict scorer for the external comparison.

```bash
python3 -m venv /tmp/asr-quality
/tmp/asr-quality/bin/pip install voi-oiwer==0.1.4 pandas jiwer rapidfuzz regex
git clone https://github.com/VoiceArenaAI/Entity_Eval_Scorer /tmp/entity-scorer
git -C /tmp/entity-scorer checkout 607927738db1d357f9479fbd5d81809dcd076c19
/tmp/asr-quality/bin/python -m bench.workloads.asr.voicearena_score "$INPUTS/monsoon/metadata.json" \
  results/monsoon-run results/monsoon-scores
/tmp/asr-quality/bin/python -m bench.workloads.asr.voicearena_score "$INPUTS/entity/metadata.json" \
  results/entity-run results/entity-scores --entity-scorer /tmp/entity-scorer
```

Read `quality.json` with the run's coverage, device health, and completion counts.
For English, `by_type.csv` and `per_entity.csv` identify which values failed.
The public scores apply to the stated subset and input-duration limit.
[Voice Arena Hindi dataset](https://huggingface.co/datasets/VoiceArena/MonsoonASR-Open-ASR-leaderboard-hi-IN) · [Voice Arena English entity dataset](https://huggingface.co/datasets/VoiceArena/Entity_ASR_Dataset) · [Official entity scorer](https://github.com/VoiceArenaAI/Entity_Eval_Scorer)

For full-length ASR clips and printed or handwritten OCR pages, see [Bodhan dataset evaluation](../datasets/bodhan.md).

For concurrent TTS waveform and intelligibility measurements, see [TTS benchmarking](tts.md).
