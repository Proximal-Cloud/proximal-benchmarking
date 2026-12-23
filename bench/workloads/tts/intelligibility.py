"""Score saved TTS waveforms with a fixed independent ASR checkpoint."""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from bench.core.config import resolve_model_dir
from bench.core.metrics import edit_distance
from bench.evidence.records import file_sha256, run_record, write_result
from bench.workloads.asr.backend import Backend
from bench.workloads.asr.entities import matches
from bench.workloads.asr.scoring import norm_words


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
    names = Counter(folder.name for folder in args.runs)
    labels = [
        folder.name if names[folder.name] == 1 else str(folder) for folder in args.runs
    ]
    if len(set(labels)) != len(labels):
        parser.error("each run must be distinct")
    run = run_record("TTS intelligibility", {}, {"runs": len(args.runs)})
    calls = []
    cache = {}
    totals = defaultdict(Counter)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "transcripts.jsonl").open("x") as log:
        for folder, label in zip(args.runs, labels):
            for line in (folder / "requests.jsonl").read_text().splitlines():
                row = json.loads(line)
                if "error" in row:
                    continue
                path = folder / row["wav"]
                digest = file_sha256(path)
                key = (digest, row["language"])
                if key not in cache:
                    issued = time.time()
                    (cache[key],) = judge.transcribe([str(path)], row["language"], 1)
                    calls.append(dict(t_start=issued, latency_s=time.time() - issued))
                counts = errors(row["text"], cache[key])
                entities = row.get("entities", ())
                counts.update(
                    entity_correct=sum(matches(entities, cache[key])),
                    entity_total=len(entities),
                )
                totals[label, row["users"], row["language"]].update(counts)
                print(
                    json.dumps(
                        {
                            "run": label,
                            "prompt_id": row.get("prompt_id"),
                            "seed": row.get("seed"),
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
            "entity_accuracy": c["entity_correct"] / c["entity_total"]
            if c["entity_total"]
            else None,
            "wer": c["word_edits"] / c["words"],
            "cer": c["char_edits"] / c["chars"],
        }
        for (run, users, lang), c in totals.items()
    ]
    write_result(args.out / "quality.json", {
        "bench": "tts_intelligibility", "run": run, "requests": calls,
        "asr_model": model, "device": args.device,
        "unique_waveforms_scored": len(cache), "groups": results,
    })


if __name__ == "__main__":
    main()
