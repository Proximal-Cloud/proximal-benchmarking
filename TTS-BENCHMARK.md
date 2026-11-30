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
"$VENVS/tts/bin/python" bench/tts_waveform.py --engine hf --device "$GPU_BACKEND" \
  --gpu 0 --users 1 2 --out results/tts-hf
```

Start the speech LM on the assigned device and verify its served name and token-ID streaming support.
Set `--base-url` to its completions API prefix.
Select `--decoder-device cpu` for host decoding, or select the server accelerator for colocated decoding.
Record the server launch arguments, version, LM precision, device assignment, and CPU allocation with the result.

```bash
"$VENVS/tts/bin/python" bench/tts_waveform.py --engine vllm --served-model indic-speak \
  --base-url http://127.0.0.1:8004/v1 --gpu 0 --decoder-device cpu \
  --users 1 2 4 8 --out results/tts-whole
"$VENVS/tts/bin/python" bench/tts_waveform.py --engine vllm --served-model indic-speak \
  --base-url http://127.0.0.1:8004/v1 --gpu 0 --decoder-device cpu \
  --users 1 2 4 8 --flush-frames 4 --lookahead-frames 8 --out results/tts-stream
"$VENVS/asr/bin/python" bench/tts_intelligibility.py results/tts-whole results/tts-stream \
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
