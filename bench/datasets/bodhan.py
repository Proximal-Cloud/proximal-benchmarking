"""Score the Bodhan ASR and OCR datasets from local Hugging Face snapshots."""

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from bench.core.metrics import edit_distance
from bench.evidence.records import publish_traces, run_record
from bench.workloads.asr.scoring import norm_words
from bench.workloads.ocr.inputs import IMG_EXT, normalized
from bench.workloads.ocr.workers import use_checkpoint_decoder

OCR_MAX_NEW_TOKENS = 128
OCR_CROP_BATCH_SIZE = 8


@dataclass(frozen=True)
class Example:
    id: str
    path: Path
    language: str
    source: str
    reference: str


def asr_examples(root):
    with (root / "manifest.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            row = json.loads(line)
            yield Example(
                row["id"], root / row["audio"], row["lang"], row["source"], row["text"]
            )


def ocr_examples(root, per_language):
    for subset, labels in (("indicpages", "ground_truth"), ("iiith_hw", "text")):
        groups = sorted((root / subset).glob("*/images"))
        if not groups:
            raise ValueError(f"no language image folders in {root / subset}")
        for folder in groups:
            images = sorted(
                (
                    p
                    for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in IMG_EXT
                ),
                key=lambda p: hashlib.sha256(
                    p.relative_to(root).as_posix().encode()
                ).digest(),
            )
            if not images:
                raise ValueError(f"no page images in {folder}")
            for image in images[:per_language]:
                label = folder.parent / labels / (image.stem + ".txt")
                yield Example(
                    image.relative_to(root).as_posix(),
                    image,
                    folder.parent.name,
                    subset,
                    label.read_text(encoding="utf-8"),
                )


def predictor(task, model_dir, device):
    import torch

    sys.path.insert(0, str(model_dir.resolve()))
    if task == "asr":
        from indic_transcribe import IndicTranscribe
        from long_form import transcribe_long

        model = IndicTranscribe.from_pretrained(
            str(model_dir), device=device, dtype=torch.float16
        )

        def predict(example):
            language = "kok" if example.language == "gom" else example.language
            return transcribe_long(model, str(example.path), language)
    else:
        from indic_ocr import IndicOCR

        model = IndicOCR.from_pretrained(
            str(model_dir), device=device, max_new_tokens=OCR_MAX_NEW_TOKENS
        )
        backend = model.recognizer.backend
        if not hasattr(backend, "batch_size"):
            raise ValueError("IndicOCR recognizer does not expose a crop batch size")
        backend.batch_size = OCR_CROP_BATCH_SIZE
        use_checkpoint_decoder(backend.processor, model_dir)

        def predict(example):
            return model.parse(str(example.path))["markdown"]

    return torch.inference_mode()(predict)


def score(task, reference, hypothesis):
    if task == "asr":
        reference, hypothesis = (
            " ".join(norm_words(s)) for s in (reference, hypothesis)
        )
    else:
        reference, hypothesis = (normalized(s) for s in (reference, hypothesis))
    words = reference.split()
    return {
        "items": 1,
        "empty": int(not hypothesis),
        "words": len(words),
        "chars": len(reference),
        "word_errors": edit_distance(words, hypothesis.split()),
        "char_errors": edit_distance(reference, hypothesis),
    }


def evaluate(task, examples, predict, out):
    totals = defaultdict(Counter)
    with (out / "items.jsonl").open("x", encoding="utf-8") as items:
        for example in examples:
            issued = time.time()
            hypothesis = predict(example)
            elapsed = time.time() - issued
            counts = score(task, example.reference, hypothesis)
            group_keys = [
                ("all",),
                ("source", example.source),
                ("language", example.language),
            ]
            if task == "ocr":
                group_keys.append(("subset_language", example.source, example.language))
            for group in group_keys:
                totals[group].update(counts)
            print(
                json.dumps(
                    dict(
                        id=example.id, t_start=issued, latency_s=elapsed,
                        language=example.language,
                        source=example.source,
                        **counts,
                    )
                ),
                file=items,
                flush=True,
            )
    if not totals:
        raise ValueError("dataset contained no examples")
    groups = []
    for group, counts in sorted(totals.items()):
        groups.append(
            dict(
                group=group,
                **counts,
                wer=counts["word_errors"] / counts["words"]
                if counts["words"]
                else None,
                cer=counts["char_errors"] / counts["chars"]
                if counts["chars"]
                else None,
            )
        )
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("asr", "ocr"))
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument(
        "--ocr-per-language",
        type=int,
        help="pages per language per subset (default: 3, 0: all)",
    )
    args = parser.parse_args(argv)
    count = args.ocr_per_language
    if count is not None and (args.task != "ocr" or count < 0):
        parser.error("--ocr-per-language requires the ocr task and a nonnegative count")
    if args.task == "ocr":
        if count is None:
            count = 3
        # Zero requests all pages. Keep it in the summary and omit the slice limit.
        page_limit = None if count == 0 else count
        examples = ocr_examples(args.dataset_dir, page_limit)
        model_settings = {
            "decoder": "checkpoint",
            "crop_batch_size": OCR_CROP_BATCH_SIZE,
            "max_new_tokens": OCR_MAX_NEW_TOKENS,
        }
    else:
        examples = asr_examples(args.dataset_dir)
        model_settings = {"decoder": "long_form", "dtype": "float16"}
    args.out.mkdir(parents=True, exist_ok=False)
    run = run_record("Bodhan " + args.task, model_settings, {"ocr_per_language": count})
    groups = evaluate(
        args.task, examples, predictor(args.task, args.model_dir, args.device), args.out
    )
    summary = {
        "bench": "bodhan_" + args.task, "run": run,
        "task": args.task,
        "dataset_dir": str(args.dataset_dir.resolve()),
        "model_dir": str(args.model_dir.resolve()),
        "device": args.device,
        "model_settings": model_settings,
        "ocr_per_language": count,
        "scores": groups,
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    publish_traces(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
