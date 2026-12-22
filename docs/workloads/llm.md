# Benchmark language models

Choose a workload before you compare models.
Run the commands from the repository root in the benchmark environment.

| Question | Workload | Command |
| --- | --- | --- |
| How many students can get timely replies across multiple turns? | Tutoring sessions with history and a shared system prompt | `python -m bench.workloads.llm.sessions --help` |
| How does throughput change with request rate? | ShareGPT or random prompts through the vLLM client | `python -m bench.workloads.llm.standard --help` |
| Can every active client use the requested context and recover information? | [Full context and retrieval](../guides/comparisons.md#full-context-capacity-and-retrieval) | `python -m bench.workloads.llm.standard --mode full-context --help` |
| How do tutor replies score against a rubric? | [Tutor judge](../guides/web.md#tutor-quality-the-judge-model) | `python -m bench.workloads.llm.judge --help` |

Use the [comparison guide](../guides/comparisons.md) to plan matched runs.
Use [saved evidence](../guides/methods.md) to check different latency limits and prices.
The [Intel B70 guide](../hardware/intel-b70/README.md) covers the four-card configuration.

## Add another LLM

1. Add it under `models:` in `config/llm_targets.yaml` (name, port, Hugging Face repo, hosted price key).
2. Add a matching case in `scripts/serve_llm.sh` (GPU, port, model, memory share).
3. Add its hosted price under `api_reference.llm` in `config/spec.yaml`.
4. Run `scripts/01_download_models.sh`, then `MODELS="<name>" scripts/run_all.sh`.

It becomes its own numbered line in the report (5. …). The total uses the cheapest LLM.
