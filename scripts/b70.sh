#!/usr/bin/env bash
# Run one Intel B70 benchmark or foreground server. See docs/hardware/intel-b70/README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

usage() {
  echo "Usage: $0 {asr|ocr|serve-llm|llm|serve-tts|tts} [benchmark options]" >&2
  exit 2
}
case ${1:-} in
  serve-llm|serve-tts) [[ $# == 1 ]] || usage ;;
  asr|ocr|llm|tts) ;;
  *) usage ;;
esac
mode=$1
shift
[[ $GPU_BACKEND == xpu ]] || { echo "Intel B70 profiles require GPU_BACKEND=xpu" >&2; exit 1; }

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TF_MACHINE=intel
port=${PORT_OVERRIDE:-18629}
base="http://127.0.0.1:$port/v1"
vllm=${VLLM_BIN:-$VENVS/vllm/bin/vllm}
cache="$HF_HOME/hub"
gemma="$cache/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d"
speak="$cache/models--bodhan-ai--indic-speak/snapshots/76e0814f189321efe550011850cd288dae366aad"
asr="$cache/models--bodhan-ai--indic-transcribe-core/snapshots/e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"
ocr="$cache/models--bodhan-ai--indic-ocr/snapshots/cd50d301d0e17e8ecb32fc49c8ccbd7914dcfc25"
server=(--host 127.0.0.1 --port "$port" --max-model-len 4096)

case "$mode" in
  serve-llm)
    export ZE_AFFINITY_MASK=0,1,2,3
    exec "$vllm" serve "$gemma" --served-model-name gemma31b-w4 "${server[@]}" \
      --tensor-parallel-size 4 --distributed-executor-backend mp --dtype float16 \
      --kv-cache-memory-bytes 4294967296 --max-num-batched-tokens 512 --max-num-seqs 32 \
      --language-model-only --enable-prefix-caching --enable-prompt-tokens-details \
      --compilation-config '{"backend":"eager","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'
    ;;
  serve-tts)
    export ZE_AFFINITY_MASK=2
    exec "$vllm" serve "$speak" --served-model-name indic-speak "${server[@]}" \
      --tensor-parallel-size 1 --dtype bfloat16 --kv-cache-memory-bytes 2147483648 \
      --max-num-batched-tokens 1024 --max-num-seqs 16 --enforce-eager --stream-interval 7
    ;;
  ocr) : "${NAYANA_INPUT:?Set NAYANA_INPUT to the snapshot directory containing ids.txt}" ;;
esac

mkdir -p results
out=$(mktemp -d "results/b70-$mode-XXXXXXXX")
echo "Benchmark output under $out" >&2
case "$mode" in
  llm)
    # The session client used no internal GPU polling in the confirmation runs.
    export GPU_BACKEND=none ZE_AFFINITY_MASK=0,1,2,3
    exec "$VENVS/bench/bin/python" -m bench.workloads.llm.sessions --profile socratic-b70-4k \
      --target gemma31b-w4 --base-url "$base" --gpu-count 4 --gpus 0,1,2,3 \
      --concurrency 21 --seed 12 --warmup-turns 1 --warmup 60 --duration 900 --grace 60 \
      --out "$out/sessions.json" "$@"
    ;;
  asr)
    export ZE_AFFINITY_MASK=3
    exec "$VENVS/asr/bin/python" -m bench.workloads.asr.served --manifest "$INPUTS/audio/manifest.tsv" \
      --model-dir "$asr" --device xpu --backend hf --dtype float16 --batch-size 20 \
      --batch-wait-ms 40 --users 20 --requests 5364 --seed 4 --out "$out/run" "$@"
    ;;
  ocr)
    export ZE_AFFINITY_MASK=2
    exec "$VENVS/ocr/bin/python" -m bench.workloads.ocr.run --repo "$ocr" \
      --omnidoc-snapshot "$NAYANA_INPUT" --page-list "$NAYANA_INPUT/ids.txt" \
      --workers 1 --passes 1 --profile-stages --crop-batch-size 8 --worker-timeout-s 150 \
      --parser-kwargs '{"device":"xpu","max_new_tokens":256}' --checkpoint-decoder \
      --out "$out/pages.json" "$@"
    ;;
  tts)
    export ZE_AFFINITY_MASK=1
    exec "$VENVS/tts/bin/python" -m bench.workloads.tts.waveform --engine vllm --model-dir "$speak" \
      --base-url "$base" --decoder-device xpu --users 1 --repeats 1 \
      --flush-frames 2 --lookahead-frames 8 --buffer-s 0.25 --out "$out/wave" "$@"
    ;;
esac
