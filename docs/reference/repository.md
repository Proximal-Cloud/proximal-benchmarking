# Repository layout

See the [benchmark package guide](../../bench/README.md) for module commands.

| Path | What it does |
| --- | --- |
| `config/spec.yaml` | student-day volumes, machine prices, utilization, latency targets, hosted prices |
| `config/llm_targets.yaml` | the LLMs to benchmark, the Socratic session shape, public-benchmark levels |
| `scripts/env.sh` | folder layout and settings; source it in every shell |
| `scripts/00_prep_machine.sh` … `02_setup_bodhan_envs.sh` | one-time setup (steps 4–7) |
| `scripts/serve_llm.sh`, `smoke_llm.sh`, `smoke_bodhan.sh` | start/stop model servers; quick checks |
| `scripts/run_all.sh` | runs every benchmark, then the report |
| `bench/execution/` | Shared quick and full run settings |
| `bench/workloads/` | LLM, ASR, TTS and OCR inputs and service checks |
| `bench/evidence/` | Versioned records and request journals |
| `bench/reporting/` · `bench/reporting/study.py` | Cost selection, offline scoring and study exports |
| `bench/workloads/llm/sessions.py` | Socratic sessions: concurrent students sharing one system prompt, with history |
| `bench/workloads/llm/standard.py` | public benchmark: `vllm bench serve` on ShareGPT |
| `bench/workloads/tts/run.py`, `bench/workloads/asr/offline.py`, `bench/workloads/ocr/run.py` | the Bodhan benchmarks |
| `bench/reporting/cost.py`, `bench/reporting/html.py` | results → `report.html` / `report.md` / `report.json` |
| `bench/datasets/public.py` | builds ASR recordings and OCR pages from public datasets |
| `app/` | CLI plan runner, nightly alerts and legacy job API |
| `bench/publish/` | Aggregate export, collection, verification, snapshot generation and R2 publishing |
| `web/` | Read-only React dashboard and Cloudflare Worker |
| `plans/` | saved run plans |
| `config/models.yaml` | workloads and the non-LLM models, for the run-plan grid |
| `tests/` | no GPU needed: `bash tests/test_end_to_end.sh` (scripts) and `python -m unittest discover -s tests` (Python suite) |
| [docs/](../README.md) | Setup, workload guides, reports and [open decisions](decisions.md) |

Keep raw benchmark results, logs and downloaded data out of Git (see `.gitignore`).
