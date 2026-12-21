"""Compare matched TTS runs and prepare anonymized native-listener pairs."""

import argparse
import csv
import json
import random
import shutil
import statistics
from collections import defaultdict
from pathlib import Path

from bench.reporting.paired import median_interval


def samples(folder):
    rows = {}
    occurrences = defaultdict(int)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    path = folder / "requests.jsonl"
    if path.exists():
        for r in sorted(
            map(json.loads, path.read_text().splitlines()), key=lambda row: row["index"]
        ):
            base = (r["prompt_id"], r["seed"], r["users"])
            key = (*base, occurrences[base])
            occurrences[base] += 1
            rows[key] = r
    return rows


def compare(pairs, out, seed, per_group):
    rng = random.Random(seed)
    groups = defaultdict(list)
    counts = []
    for restart, (ref, cand) in enumerate(pairs, 1):
        left, right = samples(ref), samples(cand)
        keys = sorted(left.keys() & right.keys())
        valid = 0
        for key in keys:
            a, b = left[key], right[key]
            if (a["text"], a["speaker"], a["language"]) != (
                b["text"],
                b["speaker"],
                b["language"],
            ):
                raise ValueError(f"prompt content differs for {key}")
            if "error" in a or "error" in b:
                continue
            valid += 1
            groups[a["language"], a["users"]].append(
                {
                    "prompt": key[0],
                    "text": a["text"],
                    "restart": restart,
                    "reference": ref / a["wav"],
                    "candidate": cand / b["wav"],
                    "duration_ratio": b["audio_s"] / a["audio_s"],
                    "e2e_delta_s": b["e2e_s"] - a["e2e_s"],
                }
            )
        counts.append(
            {
                "restart": restart,
                "reference_issued": len(left),
                "candidate_issued": len(right),
                "paired_issued": len(keys),
                "paired_valid": valid,
            }
        )
    out.mkdir(parents=True, exist_ok=False)
    listen = out / "listeners"
    listen.mkdir()
    summaries, key_rows = [], []
    with (listen / "ballot.csv").open("w", newline="") as f:
        ballot = csv.writer(f)
        ballot.writerow(["pair", "language", "text", "preference (A/B/tie)", "defects"])
        for (lang, users), rows in sorted(groups.items()):
            prompts = defaultdict(list)
            for row in rows:
                prompts[row["prompt"]].append(row)
            summary = {
                "language": lang,
                "users": users,
                "pairs": len(rows),
                "distinct_prompts": len(prompts),
            }
            for metric in ("duration_ratio", "e2e_delta_s"):
                values = [
                    statistics.median(x[metric] for x in group)
                    for group in prompts.values()
                ]
                summary[metric] = {
                    "median": statistics.median(values),
                    "ci95": median_interval(values),
                }
            summaries.append(summary)
            # One clip per prompt keeps repeated runs from dominating listening.
            pool = [rng.choice(group) for group in prompts.values()]
            random_rows = rng.sample(pool, min(per_group, len(pool)))
            remaining = [r for r in pool if r not in random_rows]
            extremes = sorted(
                remaining,
                key=lambda r: max(r["duration_ratio"], 1 / r["duration_ratio"]),
                reverse=True,
            )
            chosen = [(r, "random") for r in random_rows] + [
                (r, "duration") for r in extremes[:per_group]
            ]
            rng.shuffle(chosen)
            for row, selection in chosen:
                pair_id = f"pair-{len(key_rows) + 1:03}"
                sides = ["reference", "candidate"]
                rng.shuffle(sides)
                for label, side in zip("AB", sides):
                    shutil.copyfile(row[side], listen / f"{pair_id}-{label}.wav")
                ballot.writerow([pair_id, lang, row["text"], "", ""])
                key_rows.append(
                    {
                        "pair": pair_id,
                        "language": lang,
                        "selection": selection,
                        "A": sides[0],
                        "B": sides[1],
                        "prompt": row["prompt"],
                        "restart": row["restart"],
                        "users": users,
                    }
                )
    for filename, obj in [
        ("comparison.json", {"restarts": counts, "by_language": summaries}),
        ("private-key.json", key_rows),
    ]:
        (out / filename).write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--pair",
        nargs=2,
        type=Path,
        required=True,
        action="append",
        metavar=("REFERENCE", "CANDIDATE"),
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=1004)
    p.add_argument("--per-group", type=int, default=3)
    args = p.parse_args()
    compare(args.pair, args.out, args.seed, args.per_group)
