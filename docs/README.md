# Benchmark documentation

Start with the [decision table](benchmark-reports/hardware-comparison.md#page-12).
Check the workload, model, latency limit and quality coverage before you use a capacity number.

| Task | Where to start |
| --- | --- |
| Try the workflow without a GPU | [CPU demo and offline study](methods.md#run-a-cpu-demo) |
| Prepare a GPU host | [Requirements](../README.md#what-you-need) and [installation](../README.md#step-by-step) |
| Start and monitor a run | [Web guide](guides/web.md), [quick plan](../plans/quick.yaml) and [full plan](../plans/full.yaml) |
| Choose a workload | [Models and datasets](../DATASETS-AND-MODELS.md), [Bodhan inputs](../BODHAN-DATASETS.md), [speech recognition](../ASR-QUALITY.md), [speech synthesis](../TTS-BENCHMARK.md) and [OCR](../OCR-BENCHMARK.md) |
| Compare configurations | [Controlled trials](guides/comparisons.md), [scoring](methods.md) and [open decisions](decisions.md) |
| Prepare a decision report | [Report template and enterprise examples](guides/report.md) |
| Check reported hardware results | [Report library](benchmark-reports/README.md), [glossary](benchmark-reports/benchmark-glossary.md) and [Intel trial ledger](benchmark-reports/intel-serving.csv) |
| Repeat Intel measurements | [B70 profiles](intel-b70.md) and [Gemma measurements](intel-gemma/README.md) |
| Extend the code | [Module map](../README.md#repository-layout) and [verification](methods.md#verify-a-change) |

Keep reports for publication in the report library.
Keep the raw results, model outputs and generated studies in private storage outside Git.
