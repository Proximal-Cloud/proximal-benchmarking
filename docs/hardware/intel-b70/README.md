# Intel Arc Pro B70 benchmark profiles

Use `scripts/b70.sh` to repeat one workload at a time on the four-card B70 host.
The profiles keep the standard benchmark defaults unchanged.
All rates below are totals across the listed clients and cards.
The measured limits apply to the specified inputs and closed-loop load.

| Workload | GPU IDs | Measured result | Limit |
| --- | --- | --- | --- |
| Gemma 4 31B W4A16 | 0–3 | 21 clients, 348 output tokens/s, 0.70 s p95 first token and 57.68 ms p95 per subsequent token | At 23 clients, 95.6% of turns met both targets. At 24, token p95 exceeded 60 ms. |
| IndicOCR | 2 | 1 worker, about 0.19 pages/s and 9.35–9.46 s p95 in three short runs | Region character error was 39.4%. Xe resets interrupted both continuous 100-page runs. |
| Indic-Speak | 2 for generation, 1 for audio | 1 client, 1.33–1.34 s p95 audible start in three short runs | Every valid stream stalled. Use this profile to diagnose playback. |
| Indic-Transcribe-Core | 3 | 20 clients, 207–210 input audio seconds/s and 1.86–1.89 s p95 in three longer runs | Word error was about 13.95%. Only three of five tests passed at 21 clients. |

## Setup

Run the commands from the repository root on idle devices.
Set `DATA_ROOT` to the prepared benchmark data directory.
The launcher uses `scripts/env.sh` for the Python environments and inputs.
It loads exact model revisions from the local Hugging Face cache in offline mode.
Use the XPU build of vLLM 0.35.0 for these server profiles.
Set `VLLM_BIN` to its executable if the default vLLM environment has another version.
The media clients used PyTorch 2.15.0+xpu.

Each client creates a new directory under `results/` and accepts extra benchmark arguments.
Server commands run in the foreground on loopback port 18629.
Use a second shell with the same environment for the client after the server becomes ready.
Stop the server before switching workloads.
Set `PORT_OVERRIDE` in both shells to use another port.

## LLM

Start `scripts/b70.sh serve-llm`.
Run `scripts/b70.sh llm` for the 15-minute, 21-client test.
Use `scripts/b70.sh llm --concurrency 23 --seed 11` to check the higher load.

The 4,096-token context uses a shared 2,560-token prompt, 192 new tokens and 128 output tokens per turn.
At 3,328 tokens the client replaces history with a 256-token summary.
The server uses 4 GiB of KV cache per card, a 512-token scheduler budget and 32 sequence slots.
The 21-client run completed all 2,436 turns within both timing limits.
Median throughput per stream was 18.2 tokens/s after the first token.
The client disables its internal GPU sampler to match the confirmation runs.

## OCR

Set `NAYANA_INPUT` to the local Nayana Natural snapshot with `ids.txt`, images and references.
The test used ten Hindi and ten Kannada pages.
Run `scripts/b70.sh ocr` for one pass.
The checkpoint decoder restores spaces and characters from the generated IDs.
Allowing 256 tokens per crop reduced region character error from 47.48% at 128 tokens to 39.40% on the same pages.
Use the results for short tests only.

## TTS

Start `scripts/b70.sh serve-tts`.
Run `scripts/b70.sh tts` for the 12 seeded prompts or `scripts/b70.sh tts --users 8` to compare eight streams.
The client decodes audio every two frames with eight frames of lookahead and a 250 ms startup buffer.
Check `live_passed` against `planned` in `wave/summary.json`.
The default live test requires audible onset within 1.5 seconds, no stalls and at least 1.2 times playback speed.
The Unix timestamps delimit the measured interval for comparison with GPU samples.
Lowering the sequence cap did not resolve stalls or establish a fix for Xe resets.

## ASR

Run `scripts/b70.sh asr` for 5,364 requests from the 298 eligible Hindi, Marathi and Kannada clips in `$INPUTS/audio/manifest.tsv`.
Use seeds 4, 5 and 6 for the longer repeats.
The PyTorch worker accepts up to 20 concurrent uploads per batch.
It starts immediately when full or after a 40 ms wait.
The vLLM sequence limit does not apply to this worker.

Compare the same 894 requests with different waits.

```bash
scripts/b70.sh asr --requests 894 --seed 1 --batch-wait-ms 10
scripts/b70.sh asr --requests 894 --seed 1 --batch-wait-ms 40
```

In the matched runs, p95 fell from 3.23 to 1.93 seconds.
The shorter wait split the uploads into groups of 14 and 6.
The longer wait kept groups of 20 together until the last batch.
Check `requests_by_batch_size`, queue time, response time and per-language accuracy in `run/summary.json`.

## Related guides and results

- [Compare LLM Scaler and vLLM, profile a run and collect evidence](serving.md)
- [Reproduce the Gemma measurements](gemma.md) with the [layer scalar patch](layer-scalar.patch)
- [Read the B70 report](../../reports/intel-b70/README.md) and [trial ledger](../../reports/intel-b70/data/intel-serving.csv)
