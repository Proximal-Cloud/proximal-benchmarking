"""Apply Voice Arena's public scorers to a complete single-user request trace."""

import argparse
import csv
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ENTITY_SCORER = "607927738db1d357f9479fbd5d81809dcd076c19"


def matched(metadata, requests):
    eligible = {row["clip"]: row for row in metadata if row["eligible"]}
    if len(eligible) != sum(row["eligible"] for row in metadata):
        raise ValueError("ambiguous audio hashes")
    if (
        len(requests) != len(eligible)
        or {r["clip"] for r in requests} != eligible.keys()
    ):
        raise ValueError("expected one request for each eligible clip in one level")
    return [(eligible[r["clip"]], r) for r in requests]


def hindi(pairs):
    from voi_oiwer import oiwer

    errors = words = 0
    for row, request in pairs:
        result = oiwer(request["text"], row["lattice"], "hindi")
        errors += sum(result[4])
        words += result[5]
    return {
        "scorer_version": version("voi-oiwer"),
        "word_errors": errors,
        "reference_words": words,
        "oi_wer": errors / words if words else None,
    }


def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def english(pairs, scorer, out, deadline, offered):
    revision = subprocess.check_output(
        ["git", "-C", str(scorer), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != ENTITY_SCORER:
        raise ValueError(f"expected official scorer revision {ENTITY_SCORER}")
    benchmark, predictions = out / "benchmark.csv", out / "predictions.csv"
    fields = [
        "id",
        "sentence_id",
        "accent",
        "text",
        "entities",
        "gender",
        "domain",
        "speaker_id",
        "difficulty",
        "duration_s",
    ]
    save_csv(
        benchmark,
        (
            {
                **row,
                "entities": row["entities"]
                if isinstance(row["entities"], str)
                else json.dumps(row["entities"]),
            }
            for row, _ in pairs
        ),
        fields,
    )
    save_csv(
        predictions,
        ({"id": row["id"], "asr": r["text"]} for row, r in pairs),
        ["id", "asr"],
    )
    subprocess.run(
        [
            sys.executable,
            str(scorer / "score.py"),
            "--benchmark",
            str(benchmark),
            "--preds",
            str(predictions),
            "--out",
            str(out),
            "--workers",
            "1",
        ],
        check=True,
    )
    elapsed = {row["id"]: r["e2e_s"] for row, r in pairs}
    with (out / "per_row.csv").open() as f:
        rows = list(csv.DictReader(f))
    if {row["id"] for row in rows} != elapsed.keys() or len(rows) != len(pairs):
        raise ValueError("official scorer did not return all submitted IDs")
    passed = [r for r in rows if r["all_entities_correct"] == "True"]
    correct = sum(int(r["entities_correct"]) for r in rows)
    total = sum(int(r["entities"]) for r in rows)
    on_time = sum(elapsed[r["id"]] <= deadline for r in passed)
    return {
        "scorer_revision": revision,
        "correct": correct,
        "entities": total,
        "entity_accuracy": correct / total,
        "successes": len(passed),
        "tsr": len(passed) / len(rows),
        "on_time": on_time,
        "on_time_tsr": on_time / offered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--entity-scorer", type=Path)
    args = parser.parse_args()
    data = json.loads(args.metadata.read_text())
    requests = [
        json.loads(s) for s in (args.run / "requests.jsonl").read_text().splitlines()
    ]
    pairs = matched(data["clips"], requests)
    ok = [(row, r) for row, r in pairs if "error" not in r]
    deadline = json.loads((args.run / "summary.json").read_text())["limit_s"]
    args.out.mkdir(parents=True, exist_ok=False)
    result = {
        "dataset": data["dataset"],
        "revision": data["revision"],
        "total": len(data["clips"]),
        "offered": len(pairs),
        "completed": len(ok),
        "deadline_s": deadline,
    }
    if data["dataset"].endswith("hi-IN"):
        result.update(hindi(ok))
    elif args.entity_scorer and ok:
        result.update(english(ok, args.entity_scorer, args.out, deadline, len(pairs)))
    elif args.entity_scorer:
        result.update(
            correct=0,
            entities=0,
            successes=0,
            on_time=0,
            tsr=None,
            entity_accuracy=None,
            on_time_tsr=0 if pairs else None,
        )
    else:
        parser.error("supply --entity-scorer for English")
    (args.out / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
