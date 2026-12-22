# Gemma 4 31B on Intel Arc Pro B70

These ShareGPT bursts used INT4 weights, FP16 activations, FP16 KV and a 4,096-token context limit.
The client submitted one request per user after 16 warmups.
It ignored EOS to preserve the dataset output lengths.

| GPUs | Clients | Completed | Output tok/s | p95 first token (s) | p95 end-to-end (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 128 | 128/128 | 369.3 | 30.24 | 70.17 |
| 2 | 128 | 128/128 | 386.2 | 27.71 | 69.25 |
| 4 | 128 | 128/128 | 564.7 | 20.82 | 47.62 |
| 4 | 256 | 256/256 | 656.4 | 57.82 | 80.87 |
| 4 | 512 | 512/512 | 697.7 | 132.69 | 155.05 |

The two 128-client runs used the same two-card server and each generated 29,458 tokens from 31,306 input tokens.
Each four-card load ran once.
The separate two-card arithmetic chat test answered 128/128 questions correctly.
Subsequent LLM and media trials recorded Xe compute-engine resets across the four physical cards.

## Reproduce the two-card configuration

The experiment used a patched copy of the Gemma implementation from the pinned Intel LLM Scaler image.
The patch guards two host scalar reads when the decoder returns no residual.
Use a new working directory for the extracted file.

```bash
source scripts/env.sh
image=intel/llm-scaler-vllm@sha256:52218ad85513ab6686d4c090c83c2bd8c5b02423c63aa4dabd41837fe641fe3b
revision=52f3f65bc7a02d555763bc923bd1d9094898219d
model="$HF_HOME/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/$revision"
impl=/opt/venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py
work=$(mktemp -d)
docker run --rm --entrypoint cat "$image" "$impl" > "$work/gemma4.py"
patch -d "$work" -p1 < docs/hardware/intel-b70/layer-scalar.patch
docker run --rm --device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path \
  --shm-size 32g -p 127.0.0.1:18385:8000 -v "$HF_HOME:$HF_HOME:ro" \
  -v "$work/gemma4.py:$impl:ro" -e HF_HUB_OFFLINE=1 \
  -e ZE_AFFINITY_MASK=0,2 -e VLLM_XPU_ENABLE_XPU_GRAPH=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn --entrypoint vllm "$image" \
  serve "$model" --host 0.0.0.0 --port 8000 --served-model-name gemma31b-w4 \
  --tensor-parallel-size 2 --distributed-executor-backend mp --language-model-only \
  --dtype float16 --max-model-len 4096 --kv-cache-memory-bytes 12884901888 \
  --max-num-seqs 64 --max-num-batched-tokens 2048 \
  --compilation-config '{"backend":"eager","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,8,16,32,64]}' \
  --enable-prefix-caching --enable-prompt-tokens-details
```

In a second shell, set `model` to the same local snapshot and `dataset` to the path of `ShareGPT_V3_unfiltered_cleaned_split.json`.
Run the client twice against the same server.

```bash
for repeat in 1 2; do
  vllm bench serve --backend openai --base-url http://127.0.0.1:18385 \
    --endpoint /v1/completions --model gemma31b-w4 --tokenizer "$model" \
    --dataset-name sharegpt --dataset-path "$dataset" --num-prompts 128 \
    --max-concurrency 128 --request-rate inf --ignore-eos --temperature 0 \
    --seed 0 --num-warmups 16 --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,95,99 --save-result --save-detailed \
    --result-filename "burst-$repeat.json" --disable-tqdm
done
```

The four-card run used GPU IDs 0,1,2,3, tensor parallel size 4 and 6 GiB of KV per GPU.
It kept the same aggregate 24 GiB KV budget and scheduler settings.
