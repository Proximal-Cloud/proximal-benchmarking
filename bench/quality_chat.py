#!/usr/bin/env python3
"""Short-answer / Chatbot quality checker (MILU MCQ accuracy + pooled flips + pairwise win-rate + 10% audit).

Supports:
  - MILU multiple-choice items (`kind == "mcq"`): exact letter extraction (A-D), accuracy,
    and pooled MCQ answers-changed rate vs. baseline (<= 2% overall).
  - Open-ended items (`kind == "open"`): position-debiased pairwise judge verdicts
    (`better` / `tie` / `worse`, or swapped dual-order verdicts `verdict_ab` + `verdict_ba`).
  - Guardrail: refuses runs flagged `ignore_eos: true` (throughput-only runs cannot be quality-scored).
  - Deterministic stratified 10% human spot-check CSV export (`--sample-audit`).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quality_common import evaluate_retention_gate, load_jsonl  # noqa: E402

_LETTER_PATTERNS = (
    re.compile(r"^\s*\(?([A-D])\)?(?:\s*[:.)\-]|\s*$)", re.I),
    re.compile(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-D])\)?\b", re.I),
    re.compile(r"\b([A-D])\b"),
)


def extract_mcq_letter(text: str) -> str | None:
    """Extract a multiple-choice answer letter (A-D) from a model reply, or None if not found."""
    s = (text or "").strip()
    if not s:
        return None
    for pat in _LETTER_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(1).upper()
    return None


def resolve_pairwise_verdict(row: dict) -> tuple[str | None, bool]:
    """Return (verdict in {'better','tie','worse'}, position_consistent).

    Supports either single `verdict` or dual swapped-order `verdict_ab` and `verdict_ba`
    (where both are expressed from the candidate's perspective: better/tie/worse).
    Inconsistent swapped orders collapse to 'tie' and flag position_consistent=False.
    """
    v_ab = row.get("verdict_ab")
    v_ba = row.get("verdict_ba")
    if v_ab is not None and v_ba is not None:
        a, b = str(v_ab).strip().lower(), str(v_ba).strip().lower()
        if a == b and a in ("better", "tie", "worse"):
            return a, True
        return "tie", False
    v = row.get("verdict")
    if v is not None:
        v = str(v).strip().lower()
        if v in ("better", "tie", "worse"):
            return v, True
    return None, True


def score_chat(
    manifest: list[dict],
    outputs: dict[str, dict],
    *,
    judge_rows: dict[str, dict] | None = None,
    split: str | None = None,
) -> dict:
    """Score chatbot outputs: MILU MCQ accuracy, position-debiased open-ended win rate, and empty/truncation flags."""
    judge_rows = judge_rows or {}
    items_out = []
    by_lang: dict[str, Counter] = defaultdict(Counter)
    by_source: dict[str, Counter] = defaultdict(Counter)
    overall = Counter()

    for row in manifest:
        if split and row.get("split") != split:
            continue
        item_id = str(row["id"])
        lang = row.get("language", "unknown")
        source = row.get("source", "unknown")
        kind = row.get("kind") or ("mcq" if source == "milu" else "open")
        out = outputs.get(item_id)
        if out is None:
            items_out.append({"id": item_id, "language": lang, "source": source, "kind": kind, "missing": True})
            continue
        if out.get("ignore_eos"):
            raise ValueError(f"item {item_id} came from an ignore_eos throughput run and cannot be scored for quality")

        reply = str(out.get("response") if out.get("response") is not None else out.get("text", ""))
        empty_reply = not reply.strip()
        truncated = bool(out.get("finish_reason") == "length")

        rec = {
            "id": item_id,
            "language": lang,
            "source": source,
            "kind": kind,
            "split": row.get("split"),
            "bucket": row.get("bucket"),
            "empty_reply": empty_reply,
            "truncated": truncated,
        }
        delta = Counter(scored=1, empty=int(empty_reply), truncated=int(truncated))

        if kind == "mcq":
            ref_letter = extract_mcq_letter(str(row.get("reference") or ""))
            pred_letter = extract_mcq_letter(reply)
            correct = bool(ref_letter and pred_letter == ref_letter)
            rec.update(
                ref_letter=ref_letter,
                pred_letter=pred_letter,
                correct=correct,
                score=1.0 if correct else 0.0,
            )
            delta.update(mcq_total=1, mcq_correct=int(correct), score_sum=int(correct))
        else:
            jrow = judge_rows.get(item_id) or out
            verdict, consistent = resolve_pairwise_verdict(jrow)
            win_or_tie = verdict in ("better", "tie") if verdict else None
            rec.update(
                verdict=verdict,
                position_consistent=consistent,
                win_or_tie=win_or_tie,
                score=(1.0 if win_or_tie else 0.0) if win_or_tie is not None else None,
            )
            if verdict is not None:
                delta.update(
                    open_judged=1,
                    open_win_or_tie=int(win_or_tie),
                    open_position_inconsistent=int(not consistent),
                    score_sum=int(win_or_tie),
                )

        items_out.append(rec)
        overall.update(delta)
        by_lang[lang].update(delta)
        by_source[source].update(delta)

    def summarize_group(c: Counter) -> dict:
        scored_total = c["mcq_total"] + c["open_judged"]
        return {
            "scored": c["scored"],
            "empty_replies": c["empty"],
            "truncated_replies": c["truncated"],
            "mcq_total": c["mcq_total"],
            "mcq_accuracy": (c["mcq_correct"] / c["mcq_total"]) if c["mcq_total"] else None,
            "open_judged": c["open_judged"],
            "open_win_or_tie_rate": (c["open_win_or_tie"] / c["open_judged"]) if c["open_judged"] else None,
            "open_position_inconsistent": c["open_position_inconsistent"],
            "combined_score": (c["score_sum"] / scored_total) if scored_total else None,
        }

    return {
        "modality": "llm_short",
        "split": split or "all",
        "overall": summarize_group(overall),
        "by_language": {k: summarize_group(v) for k, v in sorted(by_lang.items())},
        "by_source": {k: summarize_group(v) for k, v in sorted(by_source.items())},
        "items": items_out,
    }


def compare_chat(
    baseline_report: dict,
    candidate_report: dict,
    *,
    overall_min_retention: float = 0.98,
    per_language_min_retention: float = 0.95,
    pooled_mcq_max_flip_rate: float = 0.02,
    resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Run two-tier retention gating plus pooled MCQ answer-flip gating against a baseline report."""
    base_by_id = {x["id"]: x for x in baseline_report["items"] if not x.get("missing")}
    paired_scores = []
    mcq_total = 0
    mcq_flips = 0
    for cand in candidate_report["items"]:
        if cand.get("missing") or cand["id"] not in base_by_id:
            continue
        base = base_by_id[cand["id"]]
        if cand.get("kind") == "mcq" and base.get("kind") == "mcq":
            mcq_total += 1
            if cand.get("pred_letter") != base.get("pred_letter"):
                mcq_flips += 1
        if base.get("score") is not None and cand.get("score") is not None:
            paired_scores.append(
                {
                    "id": cand["id"],
                    "language": cand["language"],
                    "base_score": float(base["score"]),
                    "cand_score": float(cand["score"]),
                }
            )

    ret_gate = evaluate_retention_gate(
        paired_scores,
        overall_min_retention=overall_min_retention,
        per_language_min_retention=per_language_min_retention,
        resamples=resamples,
        seed=seed,
    )
    flip_rate = (mcq_flips / mcq_total) if mcq_total else 0.0
    flip_pass = flip_rate <= pooled_mcq_max_flip_rate
    return {
        "pass": ret_gate["pass"] and flip_pass,
        "retention_gate": ret_gate,
        "pooled_mcq_flips": {
            "flipped": mcq_flips,
            "total": mcq_total,
            "flip_rate": flip_rate,
            "max_flip_rate": pooled_mcq_max_flip_rate,
            "pass": flip_pass,
        },
    }


def export_human_audit_sample(report: dict, out_csv: Path, *, fraction: float = 0.10, seed: int = 42) -> int:
    """Stratified 10% sample of judged open-ended items for native-speaker human spot checks."""
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for item in report["items"]:
        if item.get("kind") == "open" and item.get("verdict") is not None:
            by_lang[item["language"]].append(item)
    rng = random.Random(seed)
    picks = []
    for lang, rows in sorted(by_lang.items()):
        rows = sorted(rows, key=lambda r: r["id"])
        rng.shuffle(rows)
        k = max(1, round(len(rows) * fraction))
        picks.extend(rows[:k])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["id", "language", "source", "judge_verdict", "position_consistent", "human_verdict", "notes"],
        )
        w.writeheader()
        for p in picks:
            w.writerow(
                {
                    "id": p["id"],
                    "language": p["language"],
                    "source": p["source"],
                    "judge_verdict": p["verdict"],
                    "position_consistent": p["position_consistent"],
                    "human_verdict": "",
                    "notes": "",
                }
            )
    return len(picks)


def _index_by_id(path: Path) -> dict[str, dict]:
    return {str(r["id"]): r for r in load_jsonl(path)}


def main():
    """CLI entry point: score chatbot runs, optionally export a 10% human audit CSV, and gate vs. baseline."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="llm_short manifest.jsonl")
    ap.add_argument("outputs", type=Path, help="Candidate model outputs JSONL")
    ap.add_argument("--judge", type=Path, default=None, help="Candidate pairwise judge verdicts JSONL")
    ap.add_argument("--baseline", type=Path, default=None, help="Baseline model outputs JSONL")
    ap.add_argument("--baseline-judge", type=Path, default=None, help="Baseline pairwise judge verdicts JSONL")
    ap.add_argument("--split", choices=["measure", "confirm"], default=None)
    ap.add_argument("--sample-audit", type=Path, default=None, help="Write 10%% human audit CSV")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    manifest = load_jsonl(a.manifest)
    cand = score_chat(
        manifest,
        _index_by_id(a.outputs),
        judge_rows=_index_by_id(a.judge) if a.judge else None,
        split=a.split,
    )
    if a.sample_audit:
        export_human_audit_sample(cand, a.sample_audit)
    result = {"candidate": cand}
    exit_code = 0
    if a.baseline:
        base = score_chat(
            manifest,
            _index_by_id(a.baseline),
            judge_rows=_index_by_id(a.baseline_judge) if a.baseline_judge else None,
            split=a.split,
        )
        gate = compare_chat(base, cand)
        result["baseline"] = base
        result["gate"] = gate
        exit_code = 0 if gate["pass"] else 1

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
