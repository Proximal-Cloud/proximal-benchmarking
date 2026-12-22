# Benchmark OCR page parsing

Use one native IndicOCR replica per worker.
Each replica loads its own layout and recognition models and warms on the first selected page.
The closed-loop workload sends the next page when that replica finishes.
Latency starts inside the worker and ends when page Markdown and blocks are available.
It excludes worker startup, network transfer, and quality scoring.
Level throughput includes interprocess delivery to the benchmark driver.

## Run matched levels

Use a Hugging Face OmniDocBench snapshot containing OmniDocBench.json and original images in images/.
The loader joins annotations by the original image filename, selects locally available images, sorts within document source, and alternates available sources.
A partial cache limits the population this sample describes.
Use the pinned snapshot directory rather than the renamed copies in the public-inputs folder.

```bash
source scripts/env.sh
"$VENVS/ocr/bin/python" -m bench.workloads.ocr.run \
  --omnidoc-snapshot "$SNAPSHOT" --limit-pages 4 --workers 1,2 --passes 1 \
  --profile-stages --parser-kwargs '{"device":"xpu"}' --gpu 2 \
  --out results/ocr-pilot/ocr.json
```

Select the visible accelerator with the runtime environment before starting the benchmark.
The GPU option selects the physical device for telemetry.
Use the same selected pages and number of passes at each level.
The existing pages-dir and pages-per-worker options still support directory-based load tests.
The run captures page IDs, image checksums, dataset revision, annotation checksum, parser settings, checkpoint location and a workload fingerprint.
It records per-page latency, Markdown and block coordinates, planned and issued counts, distinct completions, and completed pages per second.
On-time throughput counts completed pages within the configured latency budget per wall second.
A worker exit or no progress beyond the configured worker timeout ends the sweep and preserves observed page outcomes.

With stage profiling enabled the runner times layout detection and the recognizer's run method from the pinned native parser.
Recognition includes crop handling and page assembly inside that call.
These are host elapsed times.
Use per-page records to identify whether dense pages, a particular script, or one document class drives the tail.
Include sample counts with percentiles.

## Evaluate quality

The local diagnostic pairs nonignored reference text paragraphs with predicted blocks by greedy one-to-one bounding-box IoU of at least 0.5.
It reports the matched paragraph count and micro character error rate on reference paragraphs.
Text uses NFC normalization and collapsed whitespace, retaining case and punctuation.
Unmatched reference text counts as deletions.
For each missed paragraph, the report distinguishes no overlap, overlap below the IoU threshold, and an eligible box assigned to another paragraph.
The unmatched reference character count gives the deletions due to those misses.
The boundary-space edit count gives a diagnostic score after replacing visible U+2581 markers with spaces in the predicted paragraph text.
Extra predicted blocks are outside this diagnostic, so use the full Markdown evaluation for overall parsing quality.

For a completed pass, export page-aligned Markdown and the corresponding original annotations.

```bash
python3 -m bench.workloads.ocr.export results/ocr-pilot/ocr.json "$SNAPSHOT" \
  --workers 1 --pass-number 1 --out results/ocr-pilot/eval-1
```

Point the upstream end-to-end configuration to the exported OmniDocBench.json and predictions directory.
Record the evaluator commit or image digest, matching configuration, data revision, and per-class denominators.
OmniDocBench reports text edit distance, reading-order edit distance, formula CDM and table TEDS.
Label a subset score with its selected page count and languages.
DocVQA ANLS applies to predicted answers when a document question-answering stage is present.
[OmniDocBench protocol](https://github.com/opendatalab/OmniDocBench) · [DocVQA evaluation](https://openaccess.thecvf.com/content/WACV2021/papers/Mathew_DocVQA_A_Dataset_for_VQA_on_Document_Images_WACV_2021_paper.pdf)

For tutoring deployment, add separately labeled Hindi and Kannada scans, handwritten student answers, and phone photos.
Track script, page source, input resolution, and annotation coverage.
Use proofread text for OCR scoring and human-verified structure labels for table and math comparisons.
Repeat matched levels across independent starts before selecting a replica count.
A deployment capacity claim also requires endpoint latency from scheduled arrival under queueing.

Use `--page-list FILE` to replay a known cohort in its original order.
The file contains one exact image ID per line.
Use `--crop-batch-size 1`, `4`, or `8` to vary the number of crops in each recognition call while keeping page workers, pages, and the token cap fixed.
Stage profiling records the effective crop batch size, maximum new tokens per crop, PyTorch version, and observed recognition parameter dtypes for each warm replica.
Activation and KV cache precision require separate runtime evidence.
CPU controls omit GPU telemetry.
On Intel, supply the physical GPU index to sample that card even when the worker sees it as logical device zero.
Each completed request records the longest consecutive run of one punctuation mark or symbol, and the count of visible ▁ word-boundary markers in raw Markdown.
Inspect those diagnostics together with the page image and standard quality scores.

For native IndicOCR, add `--checkpoint-decoder` to decode generated token IDs with the checkpoint's `weights/ocr/tokenizer.json`.
The default uses the model processor.
The JSON report identifies the selected decoder.
To compare decoders, keep the same page list, model revision, worker count, batch size, and token limit.
