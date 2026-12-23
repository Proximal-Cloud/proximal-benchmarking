#!/usr/bin/env bash
# Run every benchmark, then build the cost report. ~2.5-3 hours on cn14.
# Run inside tmux so a dropped SSH doesn't kill it:
#   tmux new -s bench
#   MACHINE=cdac scripts/run_all.sh 2>&1 | tee results/run_all.log
#
# MACHINE   machine type from config/spec.yaml `machines:` (cdac, ryzen, ...). Sets the
#           $/GPU-hour in the report. If unset, the report matches the hostname.
# MODELS    LLMs to benchmark, names from config/llm_targets.yaml (default: all listed there)
# What runs, in order (each one's results go to results/<machine>-<date-time>/):
#   LLM on GPU 0:   Socratic sessions at 2,4,8,16 students, then the public benchmark
#                   (ShareGPT via vllm bench serve) at 2,4,8,16 requests at once
#   Bodhan on the last GPU: TTS (one stream), ASR, OCR, then TTS batched on vLLM
# Skip parts: SKIP_LLM=1 SKIP_SOCRATIC=1 SKIP_PUBLIC=1 SKIP_BODHAN=1 SKIP_TTS_VLLM=1
# SOCRATIC_CONCURRENCY and PUBLIC_CONCURRENCY override the workload concurrency lists.
# KEEP_LLM=1  do not stop or restart an LLM that is already serving
# Quick dry run (~30 min, short levels):  QUICK=1 MACHINE=cdac scripts/run_all.sh
set -uo pipefail   # no -e: one failed benchmark should not kill a 3-hour run
cd "$(dirname "$0")/.."
source scripts/env.sh
export HF_HUB_OFFLINE=1            # everything is pre-downloaded; never wait on the network
export TF_MACHINE=${MACHINE:-${TF_MACHINE:-}}   # saved with every result file
PY="$VENVS/bench/bin/python"
"$PY" -m bench.evidence.preflight || { echo "!! Run scripts/00_prep_machine.sh to install the ATIF exporter" >&2; exit 1; }
ENGINE=${LLM_ENGINE:-vllm}
case "$ENGINE" in
  vllm|llm-scaler) ;;
  *) echo "!! unknown LLM_ENGINE: $ENGINE" >&2; exit 1 ;;
esac
if [ "$ENGINE" = llm-scaler ] && [ "${KEEP_LLM:-0}" = 1 ]; then
  echo "!! LLM Scaler runs must start their own server to capture the engine configuration" >&2
  exit 1
fi
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p results
RES=$(mktemp -d "results/${TF_MACHINE:-$(hostname -s)}-$ENGINE-$STAMP-XXXXXX") || exit 1
export BENCH_RUN_ID="$(basename "$RES")"
printf '%s\n' "$ENGINE" > "$RES/llm_engine"
if [ "$GPU_BACKEND" = xpu ]; then
  xpu-smi discovery --dump 1,2,8,16 > "$RES/xpu.log" 2>&1 || xpu-smi discovery >> "$RES/xpu.log" 2>&1
fi
domains=()
if [ "${SKIP_LLM:-0}" != 1 ]; then
  [ "${SKIP_SOCRATIC:-0}" = 1 ] || domains+=(socratic)
  [ "${SKIP_PUBLIC:-0}" = 1 ] || domains+=(short)
fi
[ "${SKIP_BODHAN:-0}" = 1 ] || domains+=(asr ocr)
if [ "${SKIP_BODHAN:-0}" != 1 ] || [ "${SKIP_TTS_VLLM:-0}" != 1 ]; then domains+=(tts); fi
finish_sweep() {
  local rc=$? state=done
  if [ "$rc" -eq 130 ] || [ "$rc" -eq 143 ]; then state=cancelled
  elif [ "$rc" -ne 0 ]; then state=partial; fi
  "$PY" -m bench.publish finish "$RES" --state "$state" || echo "Dashboard export pending: $RES" >&2
  return "$rc"
}
trap finish_sweep EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$PY" -m bench.publish begin "$RES" --machine "$TF_MACHINE" --domains "${domains[@]}" || echo "Dashboard export unavailable" >&2
PUBLIC_CLIENT=()
PORT_OVERRIDE=${PORT_OVERRIDE:-}
if [ -n "${VLLM_BENCH_CMD:-}" ]; then PUBLIC_CLIENT=(--vllm "$VLLM_BENCH_CMD"); fi
sweep_status=0
run_trial() {
  local label=$1 start rc
  shift
  start=$(date +%s)
  printf '%s\t%s\tstarted\t-\n' "$label" "$start" >> "$RES/trials.tsv"
  "$@"
  rc=$?
  printf '%s\t%s\tfinished\t%s\n' "$label" "$(date +%s)" "$rc" >> "$RES/trials.tsv"
  return "$rc"
}
echo "== run $STAMP on ${TF_MACHINE:-hostname $(hostname -s)}; results in $RES; client python: $PY"
[ -n "$TF_MACHINE" ] || echo "   (MACHINE not set: the report will pick the price by hostname; set MACHINE=cdac to be explicit)"

NGPU=$(gpu_count); NGPU=${NGPU:-0}; [ "$NGPU" -ge 1 ] || NGPU=1
LLM_GPU=${LLM_GPU:-0}
BODHAN_GPU=${BODHAN_GPU:-$((NGPU - 1))}    # cn14: GPU 2
cfg() { "$PY" -c "from bench.core.config import load_yaml; c = load_yaml('llm_targets.yaml'); $1"; }

mode=full
[ "${QUICK:-0}" = 1 ] && mode=quick
run_options() { "$PY" -m bench.execution.options "$mode" "$1" "${2:-}"; }
soc=$(run_options socratic "${SOCRATIC_CONCURRENCY:-}") || exit 1
pub=$(run_options chatbot_sharegpt "${PUBLIC_CONCURRENCY:-}") || exit 1
tts=$(run_options tts) || exit 1
ocr=$(run_options ocr) || exit 1
read -r -a SOC_ARGS <<< "$soc"
read -r -a PUB_ARGS <<< "$pub"
read -r -a TTS_ARGS <<< "$tts"
read -r -a OCR_ARGS <<< "$ocr"
printf '%s\n' "${QUICK:-0}" > "$RES/quick"
printf '%s\n' "${SOC_ARGS[1]}" > "$RES/socratic_concurrency"
printf '%s\n' "${PUB_ARGS[1]}" > "$RES/public_concurrency"

# ---------------------------------------------------------------- 4+. LLMs on GPU 0
if [ "${SKIP_LLM:-0}" != "1" ]; then
  for name in ${MODELS:-$(cfg "print(' '.join(c['models']))")}; do
    repo=$(cfg "print(c['models']['$name']['repo'])") || { echo "!! $name is not in config/llm_targets.yaml"; sweep_status=1; continue; }
    if ! have_model "$repo"; then echo "!! skipping $name: $repo is not in $HF_HOME (run scripts/01_download_models.sh)"; sweep_status=1; continue; fi
    serve_gpus=$(model_gpus "$name" "$LLM_GPU")
    gpu_n=$(awk -F, '{print NF}' <<< "$serve_gpus")
    echo "== LLM $name on GPU(s) $serve_gpus"
    base=$(cfg "print(c['models']['$name']['base_url'])")
    if [ -n "$PORT_OVERRIDE" ]; then base="http://localhost:$PORT_OVERRIDE/v1"; fi
    TOKENIZER=()
    if [ "$name" = gemma31b-w4 ] && [ -n "${GEMMA_REVISION:-}" ]; then
      snapshot="$HF_HOME/hub/models--${repo//\//--}/snapshots/$GEMMA_REVISION"
      if [ ! -s "$snapshot/config.json" ]; then
        echo "!! pinned checkpoint is missing: $snapshot"
        sweep_status=1
        continue
      fi
      TOKENIZER=(--tokenizer "$snapshot")
    fi
    started=0
    if [ "${KEEP_LLM:-0}" = "1" ]; then
      if curl -sf "$base/models" >/dev/null; then
        echo "   already serving at $base; not restarting"
        started=1
      else
        echo "!! KEEP_LLM=1 but $base is not answering. Start it with scripts/serve_llm.sh $name"
      fi
    elif PORT_OVERRIDE="$PORT_OVERRIDE" GPU_IDS=$serve_gpus MAX_SEQS=64 scripts/serve_llm.sh "$name" 2>&1 | tee "$RES/serve_$name.log"; then
      started=1
    fi
    if [ "$started" = "1" ]; then
      if [ "${SKIP_SOCRATIC:-0}" != "1" ]; then
        echo "   Socratic sessions (~45 min; log: $RES/socratic_$name.log)"
        run_trial "socratic_$name" "$PY" -m bench.workloads.llm.sessions --target "$name" --base-url "$base" --gpus "$serve_gpus" --gpu-count "$gpu_n" \
          "${SOC_ARGS[@]}" \
          --out "$RES/socratic_$name.json" > "$RES/socratic_$name.log" 2>&1 || sweep_status=1
        tail -n 6 "$RES/socratic_$name.log"
      fi
      if [ "${SKIP_PUBLIC:-0}" != "1" ]; then
        if [ -s "$INPUTS/datasets/ShareGPT_V3_unfiltered_cleaned_split.json" ]; then
          echo "   public benchmark, ShareGPT (~20 min; log: $RES/public_${name}_sharegpt.log)"
          run_trial "public_${name}_sharegpt" "$PY" -m bench.workloads.llm.standard --target "$name" --dataset sharegpt --base-url "$base" "${PUBLIC_CLIENT[@]}" "${TOKENIZER[@]}" --gpus "$serve_gpus" --gpu-count "$gpu_n" \
            --request-rate "${PUBLIC_REQUEST_RATE:-inf}" "${PUB_ARGS[@]}" \
            --out "$RES/public_${name}_sharegpt.json" > "$RES/public_${name}_sharegpt.log" 2>&1 || sweep_status=1
          tail -n 4 "$RES/public_${name}_sharegpt.log"
        else
          sweep_status=1
          echo "!! skipping the public benchmark: ShareGPT isn't in $INPUTS/datasets (run scripts/01_download_models.sh)"
        fi
      fi
    else
      sweep_status=1
      echo "!! $name did not start; see $RES/serve_$name.log"
    fi
    if [ "${KEEP_LLM:-0}" != "1" ]; then
      if [ "$ENGINE" = llm-scaler ]; then
        docker logs "tf-llm-scaler-$name" > "$RES/server_$name.log" 2>&1
      fi
      scripts/serve_llm.sh stop "$name"
    fi
  done
fi

# ---------------------------------------------------------------- 1-3. Bodhan on the last GPU
if [ "${SKIP_BODHAN:-0}" != "1" ]; then
  echo "== Bodhan models on GPU $BODHAN_GPU"
  export "${GPU_VISIBLE_ENV}=$BODHAN_GPU"
  if [ "$GPU_BACKEND" = "xpu" ]; then unset CUDA_VISIBLE_DEVICES; else unset ZE_AFFINITY_MASK; fi
  # --gpu only tells the telemetry sampler which GPU to watch.
  # TTS first: it writes the WAVs the ASR benchmark replays when there are no recordings.
  echo "   TTS, one stream end to end"
  run_trial tts_hf "$VENVS/tts/bin/python" -m bench.workloads.tts.run --mode hf --gpu "$BODHAN_GPU" --save-wav-dir "$INPUTS/tts_wavs" \
    --out "$RES/tts_hf.json" > "$RES/tts_hf.log" 2>&1 || sweep_status=1
  tail -n 3 "$RES/tts_hf.log"

  manifest="$INPUTS/audio/manifest.tsv"
  [ -s "$manifest" ] || manifest="$INPUTS/tts_wavs/manifest.tsv"
  echo "   ASR"
  asr_cmd=("$VENVS/asr/bin/python" -m bench.workloads.asr.offline --manifest "$manifest"
           --work-dir "$INPUTS/asr_utts" --gpu "$BODHAN_GPU" --out "$RES/asr.json")
  if ! run_trial asr_nemo "${asr_cmd[@]}" > "$RES/asr.log" 2>&1; then
    if [ -e "$RES/asr.json" ]; then
      echo "!! ASR failed after saving asr.json. Preserved the result. See asr.log"
      sweep_status=1
    else
      run_trial asr_hf "${asr_cmd[@]}" --backend hf >> "$RES/asr.log" 2>&1 || sweep_status=1
    fi
  fi
  tail -n 3 "$RES/asr.log"

  if [ -x "$VENVS/ocr/bin/python" ]; then
    if ! ls "$INPUTS/pages"/* >/dev/null 2>&1; then
      echo "!! no real pages in $INPUTS/pages; using placeholder pages (numbers will be optimistic)"
      "$VENVS/ocr/bin/python" -m bench.workloads.ocr.placeholders --pages-dir "$INPUTS/pages" --n 12
    fi
    echo "   OCR ($(ls "$INPUTS/pages" | wc -l) pages)"
    run_trial ocr "$VENVS/ocr/bin/python" -m bench.workloads.ocr.run --pages-dir "$INPUTS/pages" --gpu "$BODHAN_GPU" "${OCR_ARGS[@]}" \
      --out "$RES/ocr.json" > "$RES/ocr.log" 2>&1 || sweep_status=1
    tail -n 5 "$RES/ocr.log"
  else
    echo "!! skipping OCR: no $VENVS/ocr environment yet"
  fi
  unset "$GPU_VISIBLE_ENV"
fi

if [ "${SKIP_TTS_VLLM:-0}" != "1" ]; then
  echo "== TTS batched on vLLM, GPU $BODHAN_GPU"
  if PORT_OVERRIDE= LLM_ENGINE=vllm GPU_IDS=$BODHAN_GPU scripts/serve_llm.sh indic-speak; then
    run_trial tts_vllm "$PY" -m bench.workloads.tts.run --mode vllm --gpu "$BODHAN_GPU" "${TTS_ARGS[@]}" --out "$RES/tts_vllm.json" \
      > "$RES/tts_vllm.log" 2>&1 || sweep_status=1
    tail -n 4 "$RES/tts_vllm.log"
  else
    sweep_status=1
    echo "!! Indic-Speak did not start under vLLM; see $TF_HOME/logs/tf-indic-speak.log (the single-stream TTS result still counts)"
  fi
  LLM_ENGINE=vllm scripts/serve_llm.sh stop indic-speak
fi

# ---------------------------------------------------------------- report
"$PY" -m bench.reporting.cost --results "$RES" > "$RES/report.log" 2>&1 || { cat "$RES/report.log"; exit 1; }
head -n 3 "$RES/report.log"
cp "$RES/report.html" "results/report_$(basename "$RES").html"
echo
echo "Report: $(pwd)/results/report_$(basename "$RES").html"
echo "All raw results and logs: $(pwd)/$RES"
exit "$sweep_status"
