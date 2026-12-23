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

## Replay SocraticBench conversations

Use the optional [SocraticBench human evaluation data](https://github.com/GiovanniGatti/socratic-bench/tree/5bf0f8ffa246d45c4e084ec8ecb3abd6a8e9a1d3/datasets/human-eval) to compare models on the same recorded tutoring exchanges.
The pinned file contains 130 conversations and 1,905 teacher replies.
Download it once and check its SHA-256 digest before use.

```bash
mkdir -p results/inputs
input=results/inputs/socraticbench.json
curl -fsSL https://raw.githubusercontent.com/GiovanniGatti/socratic-bench/5bf0f8ffa246d45c4e084ec8ecb3abd6a8e9a1d3/datasets/human-eval/merged.json -o "$input"
echo "e91aba9f330aa1069ce2b4ff7344b532f868d45decdf15a4e29dcda0e43319b6  $input" | shasum -a 256 -c -
```

With the tutor endpoint running, measure latency and throughput.

```bash
python -m bench.workloads.llm.sessions --target gemma31b-w4 \
  --socraticbench "$input" --seed 7 --concurrency 1,4 --duration 120 \
  --out results/socraticbench_gemma31b-w4.json
```

The seed sets the order of conversations at each load level.
Each client cycles through its assigned conversations.
Each request includes the source passage and recorded turns up to a student message.
The client withholds the next teacher reply and all later turns.
For the next request it uses the recorded teacher reply so the next student message stays in context.
It skips student messages with no recorded teacher reply.
Each conversation starts a separate ATIF trajectory.

Replay keeps the original input lengths and skips calibration, padding and compaction.
The endpoint must fit the full history and reply.
Replies can stop early and have a default limit of 256 tokens.
Use `--turn-output-tokens` to change the limit.
Results include the dataset digest.
Each measurement reports `unique_inputs`, the number of distinct conversation and turn pairs requested during the window.
Repeated requests can increase cache hits, especially when the run cycles through a small dataset.
Keep replay results separate from generated session results when comparing cache use or estimating daily cost.

For a quality check, [configure the judge](../guides/web.md#tutor-quality-the-judge-model) and run a small sample first.

```bash
python -m bench.workloads.llm.judge --target gemma31b-w4 \
  --socraticbench "$input" --limit 10 --out results/judge_socraticbench.json
```

The judge command generates fresh replies in file order.
The limit counts teacher replies.
Omitting it requests all 1,905 replies and a judge call for each successful reply.
Scores use the local rubric in `config/judge.yaml`.
The [upstream SocraticBench evaluation](https://github.com/GiovanniGatti/socratic-bench) uses its own student simulation and scoring protocol.

## Add another LLM

1. Add it under `models:` in `config/llm_targets.yaml` (name, port, Hugging Face repo, hosted price key).
2. Add a matching case in `scripts/serve_llm.sh` (GPU, port, model, memory share).
3. Add its hosted price under `api_reference.llm` in `config/spec.yaml`.
4. Run `scripts/01_download_models.sh`, then `MODELS="<name>" scripts/run_all.sh`.

It becomes its own numbered line in the report (5. …). The total uses the cheapest LLM.
