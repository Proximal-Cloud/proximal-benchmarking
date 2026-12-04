"""Decode completed native-listener ballots against a private comparison key."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def tally(key, ballots):
    totals = defaultdict(Counter)
    pair_ids = set()
    for path in ballots:
        with path.open(newline="") as f:
            seen = set()
            for row in csv.DictReader(f):
                vote = row["preference (A/B/tie)"].strip().upper()
                if not vote:
                    continue
                pair = row["pair"]
                if pair in seen or pair not in key or vote not in {"A", "B", "TIE"}:
                    raise ValueError(f"invalid or duplicate vote for {pair} in {path}")
                seen.add(pair)
                pair_ids.add(pair)
                entry = key[pair]
                result = "tie" if vote == "TIE" else entry[vote]
                counts = totals[entry["language"], entry["selection"]]
                counts[result] += 1
    return {
        "distinct_pairs_rated": len(pair_ids),
        "groups": [
            {
                "language": lang,
                "selection": selection,
                **{k: counts[k] for k in ("reference", "candidate", "tie")},
            }
            for (lang, selection), counts in sorted(totals.items())
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", type=Path)
    p.add_argument("ballots", nargs="+", type=Path)
    args = p.parse_args()
    if len({path.resolve() for path in args.ballots}) != len(args.ballots):
        p.error("provide each listener ballot once")
    key = {r["pair"]: r for r in json.loads(args.key.read_text())}
    print(json.dumps(tally(key, args.ballots), indent=2))
