"""Score saved TTS waveforms with a fixed independent ASR checkpoint."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from asr_bench import Backend, norm_words
from common import edit_distance, resolve_model_dir


def errors(reference, transcript):
    words, hypothesis = norm_words(reference), norm_words(transcript)
    chars = "".join(words)
    return Counter(
        clips=1,
        words=len(words),
        chars=len(chars),
        word_edits=edit_distance(words, hypothesis),
        char_edits=edit_distance(chars, "".join(hypothesis)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--asr-model", default="bodhan-ai/indic-transcribe-core")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = resolve_model_dir(args.asr_model)
    judge = Backend("hf", model, args.device)
    cache = {}
    totals = defaultdict(Counter)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "transcripts.jsonl").open("x") as log:
        for folder in args.runs:
            for line in (folder / "requests.jsonl").read_text().splitlines():
                row = json.loads(line)
                if "error" in row:
                    continue
                path = folder / row["wav"]
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                key = (digest, row["language"])
                if key not in cache:
                    (cache[key],) = judge.transcribe([str(path)], row["language"], 1)
                counts = errors(row["text"], cache[key])
                totals[folder.name, row["users"], row["language"]].update(counts)
                print(
                    json.dumps(
                        {
                            "run": folder.name,
                            "wav": row["wav"],
                            "language": row["language"],
                            "sha256": digest,
                            "reference": row["text"],
                            "transcript": cache[key],
                            **counts,
                        },
                        ensure_ascii=False,
                    ),
                    file=log,
                    flush=True,
                )
    results = [
        {
            "run": run,
            "users": users,
            "language": lang,
            **c,
            "wer": c["word_edits"] / c["words"],
            "cer": c["char_edits"] / c["chars"],
        }
        for (run, users, lang), c in totals.items()
    ]
    (args.out / "quality.json").write_text(
        json.dumps(
            {
                "asr_model": model,
                "device": args.device,
                "unique_waveforms_scored": len(cache),
                "groups": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
