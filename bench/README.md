# Benchmark packages

Run commands from the repository root with the Python environment for the workload.
Use `python -m` with the module name.
The old top-level scripts have been removed.

| Package | What belongs here |
| --- | --- |
| [workloads](workloads/) | Inputs, model clients, workers and quality checks for one workload |
| [datasets](datasets/) | Public inputs and evaluation tools that span workloads |
| [execution](execution/) | Run settings, matched trials and the vLLM process runner |
| [core](core/) | Configuration, hardware detection, telemetry and shared metrics |
| [evidence](evidence/) | Result records, request journals, device logs and ATIF export |
| [reporting](reporting/) | Offline scoring, prices, comparisons and report generation |

## Run a command

Use `--help` to inspect a command without loading a model.

| Task | Command |
| --- | --- |
| Tutor sessions | `python -m bench.workloads.llm.sessions --help` |
| Public LLM benchmark | `python -m bench.workloads.llm.standard --help` |
| Offline transcription | `python -m bench.workloads.asr.offline --help` |
| Served transcription | `python -m bench.workloads.asr.served --help` |
| Speech synthesis | `python -m bench.workloads.tts.run --help` |
| Page recognition | `python -m bench.workloads.ocr.run --help` |
| Cost report | `python -m bench.reporting.cost --help` |
| Rescore saved results | `python -m bench.reporting.study --help` |

For a complete run, use the [setup guide](../docs/guides/getting-started.md).
For analysis of saved results, see the [comparison guide](../docs/guides/comparisons.md).

## Add a workload

Keep model dependencies inside the functions that need them.
This lets the web app and offline reports use shared code without a GPU environment.
Put workload-specific input handling and scoring beside the client.
Use [evidence records](evidence/records.py) to write results.
Map observed requests in [the ATIF exporter](evidence/atif/mapping.py).
Keep prompts, replies and file paths out of traces.
See [ATIF v2 trajectories](../docs/guides/methods.md#atif-v2-trajectories) for the files and coverage.

For a workload that the app can launch, set its `module` in [models.yaml](../config/models.yaml)
and add the run step in [plan_run.py](../app/plan_run.py).
Run `python -m unittest discover -s tests -p test_packages.py` to check the registry and command startup.
