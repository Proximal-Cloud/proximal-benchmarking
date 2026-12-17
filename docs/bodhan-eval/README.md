# Bodhan quality evaluation on Intel Arc Pro B70

On 11 December 2026, Indic-Transcribe-Core scored 16.68% word error rate on all 500 ASR clips.
IndicOCR scored 47.81% on the printed-page pilot and 26.48% on the handwritten-page pilot.

| Evaluation | Items scored / available | Languages | Word edits / reference words | WER | Character edits / reference characters | CER | Empty outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ASR | 500 / 500 | 23 | 8,526 / 51,102 | 16.68% | 20,190 / 261,794 | 7.71% | 0 |
| OCR, printed | 66 / 500 | 22 | 6,670 / 13,952 | 47.81% | 37,101 / 87,591 | 42.36% | 0 |
| OCR, handwritten | 33 / 550 | 11 | 335 / 1,265 | 26.48% | 836 / 8,886 | 9.41% | 0 |

Word error rate (WER) and character error rate (CER) count insertions, deletions and substitutions.
Each percentage divides total edits by total reference length across the scored items.
Lower values indicate closer agreement with the reference.
CER includes normalized spaces.

## ASR

![Pooled WER and CER for five speech sources, with clip counts in parentheses](asr-by-source.png)

MUCS had the highest WER (35.01%, 32 clips).
DiarBench contributed 27,930 of the 51,102 reference words, so its score has the largest weight in the pooled WER.

The FP16 model ran on GPU 0 and used the supplied language and pause-based long-form decoder for each complete clip.
The decoder used `kok` for the dataset's Konkani code `gom`.
Scoring applied Unicode NFC, lowercasing, punctuation removal and whitespace normalization to the prediction and human reference.
All audio and manifest files passed the publisher's checksum checks.
The dataset README differed from its listed checksum.

## OCR

![Pooled WER and CER for the printed and handwritten pilots, with page counts in parentheses](ocr-by-subset.png)

The pilot selected three images per language within each subset, using the lowest SHA-256 hashes of dataset-relative paths.
The model ran on GPU 2 with eight crops per recognition batch and a limit of 128 new tokens per crop.
Scoring compared full-page Markdown with the supplied text after Unicode NFC and whitespace normalization.
Case, punctuation, Markdown and reading order affect the scores.

The subsets cover different languages and page content.
The handwriting reference is the text the writer was asked to copy.
These samples cannot establish the effect of handwriting alone.
The 44 PDFs reuse printed pages and were excluded.

## Run and verification

The 599 scores come from the evaluation driver used before the CLI in this PR.
ASR and OCR each used one B70, and the jobs overlapped.
The PR CLI was checked separately on one ASR clip, one printed page and one handwritten page.
The [run guide](../../BODHAN-DATASETS.md) gives the pinned dataset and model revisions and commands.

The [aggregate scores](scores.csv) include edit counts, reference lengths and error rates.
The ASR rows group clips by source and by language.
The OCR rows group pages by subset and by language within each subset.
