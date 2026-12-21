"""Select a reproducible multilingual pilot from Sarvam's evaluation parquet."""

import argparse
import json
import random
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from bench.evidence.records import file_sha256
from bench.workloads.tts.inputs import identity

REVISION = "c68a26f375d4b2ef310017310ef81405ca7695b0"
VOICES = {"hi": "Amit", "en": "Kavya", "kn": "Deepika"}


def select(rows, per_language, seed):
    buckets = defaultdict(lambda: defaultdict(list))
    seen = set()
    for index, row in enumerate(rows):
        lang, text = row["language"], row["text"].strip()
        if (
            lang not in VOICES
            or row["eval_category"] != "high_quality"
            or (lang, text) in seen
        ):
            continue
        seen.add((lang, text))
        key = identity(lang, VOICES[lang], text)
        buckets[lang][row["usecase"]].append(
            {
                "language": lang,
                "text": text,
                "speaker": VOICES[lang],
                "seed": int(key[:7], 16),
                "prompt_id": f"sarvam-{key}",
                "source_row": index,
                "revision": REVISION,
                "usecase": row["usecase"],
            }
        )
    rng = random.Random(seed)
    groups = []
    for lang in VOICES:
        # Rotate across use cases and short, medium and long texts within each.
        strata = []
        for items in buckets[lang].values():
            items.sort(key=lambda r: len(r["text"]))
            strata.extend(
                items[i * len(items) // 3 : (i + 1) * len(items) // 3] for i in range(3)
            )
        rng.shuffle(strata)
        for items in strata:
            rng.shuffle(items)
        chosen = [x for batch in zip_longest(*strata) for x in batch if x][
            :per_language
        ]
        if len(chosen) != per_language:
            raise ValueError(f"insufficient prompts for {lang}")
        groups.append(chosen)
    return [x for batch in zip(*groups) for x in batch]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-language", type=int, default=40)
    p.add_argument("--seed", type=int, default=1004)
    p.add_argument(
        "--start-block",
        type=int,
        default=0,
        help="rotate the selected language triplets for a new matched restart",
    )
    args = p.parse_args()
    if args.per_language < 1:
        p.error("--per-language must be positive")
    if (
        file_sha256(args.parquet)
        != "244d5065fdbb6c040f22ef98ef4e153f8b06a0e840f7b66d4a1ecb6da77c3aa8"
    ):
        p.error("input differs from the pinned Sarvam parquet")
    import pyarrow.parquet as pq

    rows = select(pq.read_table(args.parquet).to_pylist(), args.per_language, args.seed)
    if not 0 <= args.start_block < args.per_language:
        p.error("start block must be in [0, per-language)")
    offset = args.start_block * len(VOICES)
    rows = rows[offset:] + rows[:offset]
    with args.out.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
