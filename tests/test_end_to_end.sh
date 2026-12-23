#!/usr/bin/env bash
# Runs the LLM + TTS-vLLM benchmarks and the cost report against a mock server.
# No GPU needed. Takes ~3 minutes.   bash tests/test_end_to_end.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$(mktemp -d)
PORT=$((18100 + RANDOM % 800))
python3 tests/mock_openai_server.py --port $PORT & MOCK=$!
trap 'kill $MOCK 2>/dev/null; [ -n "${KEEP:-}" ] && cp "$OUT"/report.* "$KEEP"/; rm -rf "$OUT"' EXIT
sleep 1.5
export TF_MACHINE=cdac
bash scripts/smoke_llm.sh mock "$PORT"
python3 -m bench.workloads.llm.sessions --target gemma31b-w4 --base-url http://localhost:$PORT/v1 \
  --concurrency 2,8 --duration 25 --warmup-turns 2 --grace 60 --turn-output-tokens 80 \
  --out "$OUT/socratic_gemma31b-w4.json"
python3 -m bench.workloads.llm.sessions --target gemma31b-w4 --base-url http://localhost:$PORT/v1 \
  --socraticbench tests/fixtures/llm/socraticbench.json --concurrency 1 --duration 3 --warmup-turns 1 \
  --turn-output-tokens 8 --out "$OUT/replay.json"
python3 - "$OUT/replay.json" <<'CHECK'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
data = json.loads(path.read_text())
assert data["dataset"] == data["profile_name"] == data["run"]["input_origin"] == "socraticbench"
assert data["tokens_per_word"] is None and not data["force_output_length"]
assert len(data["dataset_sha256"]) == 64
rows = data["levels"][0]["requests"]
assert rows and all(r["outcome"] == "completed" and not r["compacted"] for r in rows)
assert data["measurements"][0]["unique_inputs"] == 3 < len(rows)
episodes = {r["episode"] for r in rows}
manifest = json.loads((path.parent / "traces" / data["run"]["id"] / "manifest.json").read_text())
assert manifest["steps"] == len(rows) and manifest["trajectories"] == len(episodes) > 1
CHECK
python3 -m bench.workloads.tts.run --mode vllm --base-url http://localhost:$PORT/v1 --concurrency 1,4 \
  --duration 10 --warmup 2 --max-tokens 100 --out "$OUT/tts_vllm.json"
mkdir -p "$OUT/tok" && printf '[{"conversations":[]}]' > "$OUT/sharegpt.json"
python3 -m bench.workloads.llm.standard --target gemma31b-w4 --dataset sharegpt --dataset-path "$OUT/sharegpt.json" \
  --base-url http://localhost:$PORT/v1 --tokenizer "$OUT/tok" --vllm "python3 tests/fake_vllm.py" \
  --out "$OUT/public_gemma31b-w4_sharegpt.json"
cp tests/fixtures/*.json "$OUT/"   # ASR / OCR / one-stream TTS results from the Oct 29 cn14 run
python3 -m bench.reporting.cost --results "$OUT" > "$OUT/report.txt"
grep -q "| 4. Gemma 4 31B | Gemma 4 31B | Socratic" "$OUT/report.md"
grep -q "Public benchmark, ShareGPT" "$OUT/report.md"
grep -q '\$0.20 per GPU-hour (machines.cdac' "$OUT/report.md"
if grep -qi "elite\|workhorse" "$OUT/report.html"; then echo "FAIL: report still mentions elite/workhorse"; exit 1; fi
grep -q 'id="machine"' "$OUT/report.html"
grep -q "public benchmark (sharegpt)" "$OUT/report.html"
python3 -m bench.reporting.cost --results "$OUT" --machine ryzen > "$OUT/report2.txt"
grep -q '\$0.50 per GPU-hour' "$OUT/report2.txt"
python3 -m bench.reporting.cost --results "$OUT" > /dev/null   # leave report.html at the configured price
python3 - "$OUT/socratic_gemma31b-w4.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for lv in d["levels"]:
    m = lv["measurement"]
    assert m["status"] == "qualified"
    assert len(lv["requests"]) == m["issued"] == m["completed"] == lv["turns_completed_in_window"]
    assert m["joint_passed"] > 0 and all(r["outcome"] == "completed" for r in lv["requests"])
    assert lv["errors"] == 0, lv["error_samples"]
    assert lv["output_tok_per_s"] > 0 and lv["ttft_s"]["n"] > 0
    assert 0 < lv["cache_hit_rate_usage"] < 1
    assert abs(lv["cache_hit_rate_usage"] - lv["cache_hit_rate_metrics"]) < 0.05
print("socratic checks passed; cache hit", round(d["levels"][-1]["cache_hit_rate_usage"], 3))
PY
mkdir "$OUT/vllm" "$OUT/llm-scaler"
for engine in vllm llm-scaler; do
  printf '%s\n' "$engine" > "$OUT/$engine/llm_engine"
  printf '1\n' > "$OUT/$engine/quick"
  cp "$OUT"/socratic_gemma31b-w4.json "$OUT/$engine/"
done
cp "$OUT"/public_gemma31b-w4_sharegpt.json "$OUT/vllm/"
python3 -m bench.reporting.compare_llm "$OUT/vllm" "$OUT/llm-scaler" > "$OUT/compare.md"
grep -q '| vllm | vllm | ShareGPT | 2 |' "$OUT/compare.md"
grep -q '| llm-scaler | llm-scaler | ShareGPT | 8 | Missing |' "$OUT/compare.md"
grep -q 'GPU-seconds per student-day' "$OUT/compare.md"
printf '4\n' > "$OUT/vllm/socratic_concurrency"
printf '16\n' > "$OUT/vllm/public_concurrency"
python3 -m bench.reporting.compare_llm "$OUT/vllm" > "$OUT/compare-custom.md"
grep -q '| vllm | vllm | Socratic | 4 | Missing |' "$OUT/compare-custom.md"
grep -q '| vllm | vllm | ShareGPT | 16 |' "$OUT/compare-custom.md"
if grep -q '| vllm | vllm | ShareGPT | 2 |' "$OUT/compare-custom.md"; then exit 1; fi
if FAKE_PARTIAL=1 python3 -m bench.workloads.llm.standard --target gemma31b-w4 --dataset random \
    --tokenizer "$OUT/tok" --vllm "python3 tests/fake_vllm.py" --concurrency 2 --num-prompts 10 \
    --out "$OUT/partial.json"; then
  echo "FAIL: partial completions returned success"
  exit 1
fi
python3 - "$OUT" <<'PYTEST'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
m = json.loads((root / "partial.json").read_text())["measurements"][0]
assert (m["status"], m["issued"], m["completed"]) == ("failed", 10, 1), m
report = json.loads((root / "report.json").read_text())
assert report["evidence"] and "Run evidence" in (root / "report.html").read_text()
assert "OCR" in " ".join(report["missing"])
from bench.reporting.paired import median_interval
assert median_interval([1] * 5) is None
assert median_interval(list(range(6))) == (0, 5)
from bench.reporting.decision import session_point
socratic = json.loads((root / "socratic_gemma31b-w4.json").read_text())
for level in socratic["levels"]:
    level["measurement"]["status"] = "failed"
assert session_point(socratic, report["spec"]["slo"]) == (None, False)
PYTEST
# Exercise exact context lengths, three retrieval positions and a detached kernel log.
python3 - "$OUT/long.json" <<'PYDATA'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps([
    {"conversations": [{"value": f"student-{i} " + "a passage about arithmetic " * 20}]}
    for i in range(8)
]))
PYDATA
touch "$OUT/kernel.log"
python3 -m bench.workloads.llm.standard --mode full-context --target gemma31b-w4 --contexts 256 \
  --concurrency 2 --output-tokens 16 --dataset-path "$OUT/long.json" --base-url "http://localhost:$PORT/v1" \
  --device-pci 0000:64:00.0 --kernel-log "$OUT/kernel.log" --retrieval --wall-budget 30 --out "$OUT/context.json"
python3 - "$OUT" <<'PYCHECK'
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1])
import atif

for prefix in ("socratic_gemma31b-w4", "public_gemma31b-w4_sharegpt", "tts_vllm", "context", "partial"):
    data = json.loads((root / f"{prefix}.json").read_text())
    trace = root / "traces" / data["run"]["id"]
    manifest = json.loads((trace / "manifest.json").read_text())
    if prefix == "partial":
        assert not manifest["steps"] and manifest["unavailable"] == [0]
        assert not (trace / "trajectories.atif.jsonl").exists()
        continue
    assert manifest["steps"] > 0
    if prefix == "context":
        assert manifest["steps"] == 5
    for filename in ("events.atif-e.jsonl", "trajectories.atif.jsonl"):
        assert not atif.validate(trace / filename)
result = json.loads((root / "context.json").read_text())
level = result["levels"][0]
assert level["completion_status"] == level["capacity_status"] == level["retrieval_status"] == "passed", level
assert level["exact_lengths"] == level["verified_decode_concurrency"] == 2
assert level["server_limit"] == 32768 and level["total_input_tokens"] == 480
assert level["simultaneous_decode_s"] > 0 and level["joint_passed"] == 2
folder = Path(result["artifacts"])/"ctx256-c2"
assert (folder/"events.jsonl").exists() and len(json.loads((folder/"retrieval.json").read_text())) == 3
with (root/"context.csv").open() as f:
    assert next(csv.DictReader(f))["Capacity"] == "passed"
assert "32768" in (root/"context.md").read_text()
PYCHECK
# Verify that the matched runner alternates deployments and preserves input identity.
printf '["--device-pci","0000:64:00.0","--kernel-log","%s"]\n' "$OUT/kernel.log" > "$OUT/deployment.json"
python3 -m bench.execution.matched --baseline "$OUT/deployment.json" --candidate "$OUT/deployment.json" \
  --pairs 2 --seed 10 --out-dir "$OUT/pairs" -- --mode full-context --target gemma31b-w4 \
  --contexts 256 --output-tokens 16 --concurrency 2 --dataset-path "$OUT/long.json" --base-url "http://localhost:$PORT"
python3 -m bench.reporting.paired --metric output_tok_s --level 'context 256 concurrency 2' \
  --pair "$OUT/pairs/pair1-baseline.json" "$OUT/pairs/pair1-candidate.json" \
  --pair "$OUT/pairs/pair2-baseline.json" "$OUT/pairs/pair2-candidate.json"
python3 -m bench.reporting.llm "$OUT/context.json" "$OUT/context.json" "$OUT/partial.json" --out "$OUT/summary"
python3 - "$OUT" <<'PYPAIR'
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1])
runs = json.loads((root/"pairs/manifest.json").read_text())["runs"]
assert [(r["deployment"], r["seed"]) for r in runs] == [
    ("baseline", 10), ("candidate", 10), ("candidate", 11), ("baseline", 11)]
with (root/"summary.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 2 and rows[1]["Completion"] == "failed"
PYPAIR
echo "END-TO-END TEST PASSED"
