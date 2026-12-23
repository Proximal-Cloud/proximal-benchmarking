# Score the Bodhan evaluation datasets

Use the ASR and OCR environments created by `scripts/02_setup_bodhan_envs.sh`.
An account with read access to both dataset repositories is required.
Authenticate with `hf auth login` in the dataset cache environment.
The commands below use `hf download` to return each pinned snapshot path.
An existing local snapshot can also be passed directly.

```bash
source scripts/env.sh
hf="$VENVS/tts/bin/hf"
asr_data=$("$hf" download bodhan-ai/asr-eval-500 --repo-type dataset --revision 02bce42859841fd8e5a4ed97c962b16f6d969b4e)
ocr_data=$("$hf" download bodhan-ai/indic-ocr-sample-data --repo-type dataset --revision 8e0908e305650cb94dee3d0f8f987a66dab5349b)
asr_model=$("$hf" download bodhan-ai/indic-transcribe-core --revision e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537)
ocr_model=$("$hf" download bodhan-ai/indic-ocr --revision cd50d301d0e17e8ecb32fc49c8ccbd7914dcfc25)
ZE_AFFINITY_MASK=0 "$VENVS/asr/bin/python" -m bench.datasets.bodhan asr \
  --dataset-dir "$asr_data" --model-dir "$asr_model" --out results/bodhan-asr
ZE_AFFINITY_MASK=2 "$VENVS/ocr/bin/python" -m bench.datasets.bodhan ocr \
  --dataset-dir "$ocr_data" --model-dir "$ocr_model" --out results/bodhan-ocr
```

ASR scores all 500 manifest clips against the human `text` reference.
It uses FP16, the supplied language, and the checkpoint's long-form decoder on complete recordings, including clips over 30 seconds.
The dataset's Konkani code `gom` maps to the model code `kok`.
ASR scoring applies Unicode NFC, lowercasing, punctuation removal and whitespace normalization.

OCR compares full-page Markdown with the supplied page text.
The checkpoint decoder uses eight crops per recognition batch and a 128-token limit per crop.
The default pilot selects three images per language in each subset by SHA-256 order of dataset-relative paths.
It selects 66 printed and 33 handwritten pages at the pinned revision.
Pass `--ocr-per-language 0` to score all 500 printed and 550 handwritten images.
The evaluator uses the images in the local snapshot.
For a full run, check the two source counts in `summary.json` against these totals.
The PDFs reuse printed pages and are excluded.
OCR scoring applies NFC and whitespace normalization and keeps punctuation, case and Markdown.

Each run requires a new output directory.
`items.jsonl` stores IDs and edit counts without transcripts, predictions or page images.
`summary.json` records the input paths, settings and pooled WER and CER as fractions.
The `model_settings` field identifies the decoder.
It also records the precision for ASR or the crop batch size and token limit for OCR.
The numerator is the sum of edit distances and the denominator is the total reference word or character count.
CER includes normalized spaces.
Empty predictions count as deletions.
The breakdowns cover language and source, plus language within each OCR subset.
If inference fails, completed item records remain available and the run exits before producing a summary.

See the [Intel Arc Pro B70 evaluation results](../reports/bodhan/README.md) for measured error rates, charts and coverage.
