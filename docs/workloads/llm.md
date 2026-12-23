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

## What the socratic profile measures

The default session test measures latency, throughput and prefix cache use.
It runs offline against a local model without a dataset download.
All students share the same tutor instructions.
Each student gets a separate history, new questions about equal groups and worked examples with different quantities.
This gives each turn a clear task while keeping input lengths close to the profile targets.
The client adds the model's reply to the next request.
It simulates earlier turns and summaries to control the context length.
Use the judge for teaching quality.

Before the run, the client sends a fixed sample of the same text to `/tokenize`.
It divides the returned token count by the actual word count.
If tokenization is unavailable, it estimates 1.33 tokens per word.
Use `--corpus PATH` to sample a UTF-8 text file for reading exercises instead.
Short passages repeat to fill the budget.
The model endpoint receives excerpts during calibration and inference.
Compare runs with the same prompt source and settings.
Older results used unrelated words and a repeated word for calibration.

## Add another LLM

1. Add it under `models:` in `config/llm_targets.yaml` (name, port, Hugging Face repo, hosted price key).
2. Add a matching case in `scripts/serve_llm.sh` (GPU, port, model, memory share).
3. Add its hosted price under `api_reference.llm` in `config/spec.yaml`.
4. Run `scripts/01_download_models.sh`, then `MODELS="<name>" scripts/run_all.sh`.

It becomes its own numbered line in the report (5. …). The total uses the cheapest LLM.
