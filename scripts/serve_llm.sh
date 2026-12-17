#!/usr/bin/env bash
# Start (or stop) one vLLM server and wait until it answers. Runs from the
# $VENVS/vllm Python env (no sudo needed), or in Docker if 00_prep_machine.sh was
# run with USE_DOCKER=1. The choice is in $TF_HOME/.runtime; override with RUNTIME=docker|venv.
#
#   scripts/serve_llm.sh gemma31b-w4        # GPU 0, port 8001
#   scripts/serve_llm.sh gemma26b-a4b-fp8   # GPU 1, port 8002
#   scripts/serve_llm.sh gemma31b-tp2       # GPUs 1+2, port 8003 (stop 26b and Bodhan first)
#   scripts/serve_llm.sh indic-speak        # GPU 2, port 8004 (TTS speech LM)
#   scripts/serve_llm.sh stop <name>|all
#
# Variants (env vars):
#   KV_FP8=1    store the KV cache in 8-bit: ~2x more students fit in memory (test quality!)
#   BF16=1      use unquantized Google weights (26b and tp2 only), if FP8 fails to load on A100
#   PREFIX_CACHE=0   turn prefix caching off (the cache-off baseline run)
#   MAX_SEQS=N  cap on concurrent sequences (default 64; run_all.sh uses 256 for the short-request benchmark)
#   MAX_MODEL_LEN=N  context length for the tutor LLMs (default 40960); raise it to run sessions
#               without history compaction. Longer contexts leave less KV cache for other students.
#   GPU_IDS=0   put the model on other GPU(s) than its default, e.g. on a 1-GPU machine
#   PORT_OVERRIDE=9001   serve on another port
#   LLM_STARTUP_TIMEOUT=2700   readiness timeout in seconds
#   LLM_ENFORCE_EAGER=1   disable torch.compile and graph capture
#   LLM_GPU_MEMORY_UTIL=0.80   override the fraction of GPU memory vLLM may use
#   LLM_MAX_BATCHED_TOKENS=1024   override the token budget per scheduler step
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

RUNTIME=${RUNTIME:-$(cat "$TF_HOME/.runtime" 2>/dev/null || echo venv)}
engine=${LLM_ENGINE:-vllm}
prefix=tf-
startup_default=900
case "$engine" in
  vllm) ;;
  llm-scaler)
    [ "$GPU_BACKEND" = xpu ] || { echo "!! LLM Scaler requires Intel XPU" >&2; exit 1; }
    RUNTIME=docker
    prefix=tf-llm-scaler-
    startup_default=2700
    VLLM_IMAGE=${LLM_SCALER_IMAGE:-intel/llm-scaler-vllm:1.5}
    ;;
  *) echo "!! unknown LLM_ENGINE: $engine" >&2; exit 1 ;;
esac
LOGDIR="$TF_HOME/logs"; mkdir -p "$LOGDIR"

stop_one() {  # $1 = tf-<name>
  if [ "$RUNTIME" = "docker" ]; then docker rm -f "$1" >/dev/null 2>&1 || true
  elif [ -f "$LOGDIR/$1.pid" ]; then
    pid=$(cat "$LOGDIR/$1.pid"); kill -- -"$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    rm -f "$LOGDIR/$1.pid"
  fi
}

name=${1:?usage: serve_llm.sh <name> | stop <name|all>}
if [ "$name" = "stop" ]; then
  which=${2:-all}
  if [ "$which" = "all" ]; then
    if [ "$RUNTIME" = "docker" ]; then docker ps -a --format '{{.Names}}' | while read -r service; do
      case "$engine:$service" in
        vllm:tf-llm-scaler-*) ;;
        "$engine:$prefix"*) stop_one "$service" ;;
      esac
    done
    else for f in "$LOGDIR"/tf-*.pid; do [ -e "$f" ] && stop_one "$(basename "$f" .pid)"; done; fi
  else stop_one "$prefix$which"; fi
  exit 0
fi

service="$prefix$name"
startup_timeout=${LLM_STARTUP_TIMEOUT:-$startup_default}
if [[ ! "$startup_timeout" =~ ^[1-9][0-9]*$ ]]; then
  echo "!! LLM_STARTUP_TIMEOUT must be a positive integer in seconds" >&2
  exit 1
fi
MAXLEN=${MAXLEN:-40960}
EXTRA=()
case "$name" in
  gemma31b-w4)
    GPUS=0; PORT=8001; MEM=0.92
    MODEL=google/gemma-4-31B-it-qat-w4a16-ct ;;
  gemma26b-a4b-fp8)
    GPUS=1; PORT=8002; MEM=0.92
    MODEL=RedHatAI/gemma-4-26B-A4B-it-FP8-Dynamic
    if [ "${BF16:-0}" = "1" ]; then GPUS=1,2; MODEL=google/gemma-4-26B-A4B-it; EXTRA+=(--tensor-parallel-size 2); fi ;;
  gemma31b-tp2)
    GPUS=1,2; PORT=8003; MEM=0.92
    MODEL=RedHatAI/gemma-4-31B-it-FP8-block; EXTRA+=(--tensor-parallel-size 2)
    if [ "${BF16:-0}" = "1" ]; then MODEL=google/gemma-4-31B-it; MEM=0.95; fi ;;
  indic-speak)
    GPUS=2; PORT=8004; MEM=0.85; MAXLEN=4096
    MODEL=bodhan-ai/indic-speak ;;
  *) echo "unknown model name: $name"; exit 1 ;;
esac
if [ "$name" != "indic-speak" ] && [ -n "${MAX_MODEL_LEN:-}" ]; then MAXLEN=$MAX_MODEL_LEN; fi

# Overrides for other machines.
# Expand a single XPU id to two cards when one card cannot hold this model.
GPUS=$(model_gpus "$name" "${GPU_IDS:-$GPUS}")
case "$GPUS" in 0|0,*) CPUS=$CPUS_GPU0 ;; *) CPUS=$CPUS_GPU12 ;; esac
PORT=${PORT_OVERRIDE:-$PORT}
# CPU pinning uses cn14's core layout; skip it where those cores don't exist.
PIN=(taskset -c "$CPUS")
if [ -z "$CPUS" ] || ! taskset -c "$CPUS" true 2>/dev/null; then PIN=(); CPUSET=(); else CPUSET=(--cpuset-cpus "$CPUS"); fi

if [ "$name" != "indic-speak" ]; then
  EXTRA+=(--language-model-only)             # text only: skip the vision tower, more room for KV cache
fi
[ "${KV_FP8:-0}" = "1" ] && EXTRA+=(--kv-cache-dtype fp8)
[ "${LLM_ENFORCE_EAGER:-0}" = "1" ] && EXTRA+=(--enforce-eager)
if [ -n "${LLM_MAX_BATCHED_TOKENS:-}" ]; then
  EXTRA+=(--max-num-batched-tokens "$LLM_MAX_BATCHED_TOKENS")
fi
tp_n=$(awk -F, '{print NF}' <<< "$GPUS")
if [ "$tp_n" -gt 1 ] && [[ " ${EXTRA[*]-} " != *" --tensor-parallel-size "* ]]; then
  EXTRA+=(--tensor-parallel-size "$tp_n")
  # Single-node XPU does not need Ray. mp uses the GPUs in ZE_AFFINITY_MASK.
  [ "$GPU_BACKEND" = "xpu" ] && EXTRA+=(--distributed-executor-backend mp)
fi
if [ "$GPU_BACKEND" = "xpu" ] && [ "$name" = "gemma31b-w4" ] && [ "$tp_n" -eq 1 ] && [ "${TP:-auto}" != "1" ]; then
  echo "!! One XPU cannot hold --max-model-len $MAXLEN for $name."
  echo "   A 32GB B70 has about 3 GiB left for KV cache; 40960 needs about 7 GiB."
  echo "   Use two GPUs, or re-run with TP=1 MAXLEN=3456 for a smoke test only."
  exit 1
fi
if [ "$GPU_BACKEND" = "xpu" ] && [ "$name" = "gemma31b-w4" ] && [ "$tp_n" -gt 1 ]; then
  echo "== XPU: $name on GPU(s) $GPUS, tensor parallel $tp_n (one 32GB card cannot hold the 40K context)"
fi

if [ "$name" = gemma31b-w4 ] && [ -n "${GEMMA_REVISION:-}" ]; then
  EXTRA+=(--revision "$GEMMA_REVISION" --tokenizer-revision "$GEMMA_REVISION")
fi
ARGS=(--served-model-name "$name"
  --max-model-len "$MAXLEN" --gpu-memory-utilization "${LLM_GPU_MEMORY_UTIL:-$MEM}"
  --max-num-seqs "${MAX_SEQS:-64}"
  --enable-prompt-tokens-details
  "${EXTRA[@]}")
if [ "${PREFIX_CACHE:-1}" = "1" ]; then ARGS+=(--enable-prefix-caching); else ARGS+=(--no-enable-prefix-caching); fi

stop_one "$service"
if curl -sf --max-time 3 "http://localhost:$PORT/v1/models" >/dev/null; then
  echo "!! An LLM is already serving on port $PORT. Stop it before starting $service." >&2
  exit 1
fi
echo "== starting $service ($RUNTIME, $GPU_BACKEND): $MODEL on GPU(s) $GPUS, port $PORT"
printf '   serve arguments:'
printf ' %q' "${ARGS[@]}"
printf '\n'
if [ "$RUNTIME" = docker ]; then
  docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1 || docker pull "$VLLM_IMAGE"
  docker image inspect --format '   image: {{.Id}} {{json .RepoDigests}}' "$VLLM_IMAGE"
else
  [ -x "$VENVS/vllm/bin/vllm" ] || { echo "!! $VENVS/vllm missing: run scripts/00_prep_machine.sh"; exit 1; }
  "$VENVS/vllm/bin/python" -c 'from importlib.metadata import version; print("   vLLM package:", version("vllm"))'
fi
if [ "$RUNTIME" = "docker" ]; then
  if [ "$engine" = llm-scaler ]; then
    docker run -d --name "$service" \
      --device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path \
      --shm-size 32g "${CPUSET[@]}" -p "127.0.0.1:$PORT:8000" \
      -v "$HF_HOME:/root/.cache/huggingface" -e HF_HOME=/root/.cache/huggingface \
      -e HF_HUB_OFFLINE=1 -e ZE_AFFINITY_MASK="$GPUS" \
      -e VLLM_WORKER_MULTIPROC_METHOD=spawn --entrypoint vllm "$VLLM_IMAGE" \
      serve "$MODEL" --host 0.0.0.0 --port 8000 "${ARGS[@]}" >/dev/null
  elif [ "$GPU_BACKEND" = "xpu" ]; then
    docker run -d --name "$service" \
      --device /dev/dri -v /dev/dri/by-path:/dev/dri/by-path \
      --ipc=host --shm-size 16g \
      "${CPUSET[@]}" -p "$PORT:8000" \
      -v "$HF_HOME:/root/.cache/huggingface" -e HF_HUB_OFFLINE=1 -e ZE_AFFINITY_MASK="$GPUS" \
      "$VLLM_IMAGE" --model "$MODEL" "${ARGS[@]}" >/dev/null
  else
    docker run -d --name "$service" \
      --gpus "\"device=$GPUS\"" --ipc=host --shm-size 16g \
      "${CPUSET[@]}" -p "$PORT:8000" \
      -v "$HF_HOME:/root/.cache/huggingface" -e HF_HUB_OFFLINE=1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
      "$VLLM_IMAGE" --model "$MODEL" "${ARGS[@]}" >/dev/null
  fi
  alive() { [ "$(docker inspect -f '{{.State.Running}}' "$service" 2>/dev/null)" = true ]; }
  logs()  { docker logs --tail 60 "$service"; }
else
  if [ "$GPU_BACKEND" = "xpu" ] && ! command -v ocloc >/dev/null 2>&1; then
    echo "!! ocloc is not on PATH. Triton cannot compile XPU kernels."
    echo "   Install it, then re-run: sudo apt-get install -y intel-ocloc"
    exit 1
  fi
  # ZE_AFFINITY_MASK on Intel XPU; CUDA_VISIBLE_DEVICES on NVIDIA. Do not set both.
  # Do not pass this through `env -u`: options after NAME=VALUE are treated as the program.
  if [ "$GPU_BACKEND" = "xpu" ]; then unset CUDA_VISIBLE_DEVICES; else unset ZE_AFFINITY_MASK; fi
  export "${GPU_VISIBLE_ENV}=$GPUS" HF_HUB_OFFLINE=1
  setsid nohup "${PIN[@]}" \
    "$VENVS/vllm/bin/vllm" serve "$MODEL" --host 127.0.0.1 --port "$PORT" "${ARGS[@]}" \
    > "$LOGDIR/$service.log" 2>&1 < /dev/null &
  echo $! > "$LOGDIR/$service.pid"
  alive() { kill -0 "$(cat "$LOGDIR/$service.pid")" 2>/dev/null; }
  logs()  { tail -n 60 "$LOGDIR/$service.log"; }
  echo "   log: $LOGDIR/$service.log"
fi

echo -n "== waiting up to ${startup_timeout}s for http://localhost:$PORT "
deadline=$((SECONDS + startup_timeout))
while [ "$SECONDS" -lt "$deadline" ]; do
  if curl -sf --max-time 3 "http://localhost:$PORT/v1/models" >/dev/null; then echo " ready"; exit 0; fi
  if ! alive; then echo; echo "!! server exited. Last log lines:"; logs; exit 1; fi
  remaining=$((deadline - SECONDS))
  [ "$remaining" -gt 0 ] || break
  echo -n "."; sleep "$((remaining < 5 ? remaining : 5))"
done
echo; echo "!! not ready after ${startup_timeout}s. Last log lines:"; logs; exit 1
