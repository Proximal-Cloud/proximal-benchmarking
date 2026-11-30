"""Score saved ASR requests using a versioned, reference-only annotation file."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path


def tokens(text):
    # Preserve internal decimal points, numeric signs, and Devanagari marks.
    text = unicodedata.normalize("NFC", text).casefold()
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    return re.sub(r"\.(?!\d)|,(?!\d)|(?<!\d),|[।॥;:!?“”\"()]", " ", text).split()


def matches(entities, transcript):
    words = tokens(transcript)
    candidates = []
    for entity in entities:
        variants = [tokens(text) for text in [entity["text"], *entity["aliases"]]]
        candidates.append(
            sorted(
                {
                    (i, i + len(v))
                    for v in variants
                    if v
                    for i in range(len(words) - len(v) + 1)
                    if words[i : i + len(v)] == v
                }
            )
        )

    @cache
    def best(index, start):
        if index == len(entities):
            return ()
        options = [(False,) + best(index + 1, start)]
        for left, right in candidates[index]:
            if left >= start:
                options.append((True,) + best(index + 1, right))
        return max(options, key=lambda path: (sum(path), path))

    return best(0, 0)


def score(annotations, requests, limit):
    clips = {row["clip"]: row for row in annotations["clips"]}
    if len(clips) != len(annotations["clips"]):
        raise ValueError("duplicate annotated clip")
    for row in clips.values():
        last = 0
        for entity in row["entities"]:
            start, end = entity["start"], entity["end"]
            if (
                not last <= start < end <= len(row["reference"])
                or row["reference"][start:end] != entity["text"]
            ):
                raise ValueError(f"invalid reference span in {row['clip']}")
            last = end
    levels = defaultdict(Counter)
    types = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    for r in requests:
        if r["language"] != annotations["language"]:
            continue
        if r["id"] in seen:
            raise ValueError(f"duplicate request {r['id']}")
        seen.add(r["id"])
        users, _ = r["id"].split("-", 1)
        counts = levels[users]
        counts["offered"] += 1
        entities = clips[r["clip"]]["entities"]
        if not entities:
            continue
        counts["eligible"] += 1
        if "error" in r:
            counts["failed"] += 1
            continue
        flags = matches(entities, r["text"])
        counts.update(
            completed=1,
            correct=sum(flags),
            entities=len(flags),
            successes=int(all(flags)),
            on_time=int(all(flags) and r["e2e_s"] <= limit),
        )
        for ent, flag in zip(entities, flags, strict=True):
            types[users][ent["kind"]].update(entities=1, correct=int(flag))

    def ratio(n, d):
        return n / d if d else None

    return {
        u: {
            **c,
            "entity_accuracy": ratio(c["correct"], c["entities"]),
            "tsr": ratio(c["successes"], c["completed"]),
            "on_time_tsr": ratio(c["on_time"], c["eligible"]),
            "by_type": {
                kind: {
                    **counts,
                    "entity_accuracy": ratio(counts["correct"], counts["entities"]),
                }
                for kind, counts in types[u].items()
            },
        }
        for u, c in levels.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    annotation_bytes = args.annotations.read_bytes()
    annotations = json.loads(annotation_bytes)
    if annotations["version"] != 1:
        parser.error("unsupported annotation version")
    limit = json.loads((args.run / "summary.json").read_text())["limit_s"]
    with (args.run / "requests.jsonl").open() as requests:
        print(
            json.dumps(
                {
                    "review": annotations["review"],
                    "annotation_sha256": hashlib.sha256(annotation_bytes).hexdigest(),
                    "deadline_s": limit,
                    "levels": score(annotations, map(json.loads, requests), limit),
                },
                indent=2,
            )
        )
