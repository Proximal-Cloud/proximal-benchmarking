#!/usr/bin/env python3
"""ASR quality checker (WER for English, CER + WER with Indic normalization, entity accuracy, two-tier gate).

Scores single unconcatenated clips against a frozen ASR manifest.jsonl.
Accepts either generic prediction JSONL (`{"id": "...", "hypothesis": "..."}`)
or `bench/served_asr.py` `requests.jsonl` (matched by `id` or audio filename / SHA-256).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_entities import matches as entity_matches  # noqa: E402
from quality_common import (  # noqa: E402
    char_error_counts,
    evaluate_error_rate_gate,
    load_jsonl,
    normalize_asr_text,
    word_error_counts,
)


def _index_predictions(rows: list[dict]) -> dict[str, dict]:
    idx = {}
    for r in rows:
        if r.get("error"):
            continue
        hyp = r.get("hypothesis") if r.get("hypothesis") is not None else r.get("transcript", r.get("text"))
        if hyp is None:
            continue
        rec = {**r, "hypothesis": str(hyp)}
        for key in (r.get("id"), r.get("clip"), r.get("audio"), Path(str(r.get("audio", ""))).name if r.get("audio") else None):
            if key:
                idx[str(key)] = rec
    return idx


def score_asr(
    manifest: list[dict],
    predictions: dict[str, dict],
    *,
    split: str | None = None,
) -> dict:
    """Score single-clip ASR hypotheses against a manifest: WER, CER, and optional entity accuracy."""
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
        pred = None
        for k in (item_id, row.get("sha256"), row.get("input"), Path(str(row.get("input", ""))).name if row.get("input") else None):
            if k and str(k) in predictions:
                pred = predictions[str(k)]
                break
        if pred is None:
            items_out.append({"id": item_id, "language": lang, "source": source, "missing": True})
            continue

        ref_norm = normalize_asr_text(str(row.get("reference") or ""), lang=lang)
        hyp_norm = normalize_asr_text(pred["hypothesis"], lang=lang)
        w_ed, w_ref = word_error_counts(ref_norm, hyp_norm)
        c_ed, c_ref = char_error_counts(ref_norm.replace(" ", ""), hyp_norm.replace(" ", ""))

        entities = row.get("entities") or []
        ent_ok = sum(entity_matches(entities, pred["hypothesis"])) if entities else 0
        ent_tot = len(entities)

        rec = {
            "id": item_id,
            "language": lang,
            "source": source,
            "split": row.get("split"),
            "bucket": row.get("bucket"),
            "word_edits": w_ed,
            "ref_words": w_ref,
            "wer": (w_ed / w_ref) if w_ref else 0.0,
            "char_edits": c_ed,
            "ref_chars": c_ref,
            "cer": (c_ed / c_ref) if c_ref else 0.0,
            "primary_metric": "wer" if lang == "en" else "cer",
            "entity_correct": ent_ok,
            "entity_total": ent_tot,
        }
        items_out.append(rec)

        delta = Counter(
            scored=1,
            word_edits=w_ed,
            ref_words=w_ref,
            char_edits=c_ed,
            ref_chars=c_ref,
            entity_correct=ent_ok,
            entity_total=ent_tot,
        )
        overall.update(delta)
        by_lang[lang].update(delta)
        by_source[source].update(delta)

    def summarize_group(c: Counter) -> dict:
        out = {
            "scored": c["scored"],
            "wer": (c["word_edits"] / c["ref_words"]) if c["ref_words"] else None,
            "cer": (c["char_edits"] / c["ref_chars"]) if c["ref_chars"] else None,
        }
        if c["entity_total"]:
            out["entity_accuracy"] = c["entity_correct"] / c["entity_total"]
            out["entity_total"] = c["entity_total"]
        return out

    return {
        "modality": "asr",
        "split": split or "all",
        "overall": summarize_group(overall),
        "by_language": {k: summarize_group(v) for k, v in sorted(by_lang.items())},
        "by_source": {k: summarize_group(v) for k, v in sorted(by_source.items())},
        "items": items_out,
    }


def compare_asr(
    baseline_report: dict,
    candidate_report: dict,
    *,
    overall_max_delta_pp: float = 0.5,
    per_language_floor_pp: float = 1.5,
    per_language_ci_threshold_pp: float = 0.5,
    resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Compare candidate vs baseline using WER for English and CER for Indic languages."""
    base_by_id = {x["id"]: x for x in baseline_report["items"] if not x.get("missing")}
    en_paired, indic_paired = [], []
    for cand in candidate_report["items"]:
        if cand.get("missing") or cand["id"] not in base_by_id:
            continue
        base = base_by_id[cand["id"]]
        if cand["language"] == "en":
            en_paired.append(
                {
                    "id": cand["id"],
                    "language": "en",
                    "base_edits": base["word_edits"],
                    "base_total": base["ref_words"],
                    "cand_edits": cand["word_edits"],
                    "cand_total": cand["ref_words"],
                }
            )
        else:
            indic_paired.append(
                {
                    "id": cand["id"],
                    "language": cand["language"],
                    "base_edits": base["char_edits"],
                    "base_total": base["ref_chars"],
                    "cand_edits": cand["char_edits"],
                    "cand_total": cand["ref_chars"],
                }
            )

    gates = {}
    passed = True
    if en_paired:
        gates["english_wer"] = evaluate_error_rate_gate(
            en_paired,
            overall_max_delta_pp=overall_max_delta_pp,
            per_language_floor_pp=per_language_floor_pp,
            per_language_ci_threshold_pp=per_language_ci_threshold_pp,
            resamples=resamples,
            seed=seed,
        )
        passed = passed and gates["english_wer"]["pass"]
    if indic_paired:
        gates["indic_cer"] = evaluate_error_rate_gate(
            indic_paired,
            overall_max_delta_pp=overall_max_delta_pp,
            per_language_floor_pp=per_language_floor_pp,
            per_language_ci_threshold_pp=per_language_ci_threshold_pp,
            resamples=resamples,
            seed=seed,
        )
        passed = passed and gates["indic_cer"]["pass"]
    return {"pass": passed and bool(gates), **gates}


def main():
    """CLI entry point: score ASR hypotheses and optionally enforce two-tier gating against a baseline."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="ASR manifest.jsonl")
    ap.add_argument("predictions", type=Path, help="Candidate predictions or served_asr requests.jsonl")
    ap.add_argument("--baseline", type=Path, default=None, help="Baseline predictions JSONL for two-tier gating")
    ap.add_argument("--split", choices=["measure", "confirm"], default=None)
    ap.add_argument("--overall-max-delta-pp", type=float, default=0.5)
    ap.add_argument("--per-language-floor-pp", type=float, default=1.5)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    manifest = load_jsonl(a.manifest)
    cand_report = score_asr(manifest, _index_predictions(load_jsonl(a.predictions)), split=a.split)
    result = {"candidate": cand_report}
    exit_code = 0
    if a.baseline:
        base_report = score_asr(manifest, _index_predictions(load_jsonl(a.baseline)), split=a.split)
        gate = compare_asr(
            base_report,
            cand_report,
            overall_max_delta_pp=a.overall_max_delta_pp,
            per_language_floor_pp=a.per_language_floor_pp,
        )
        result["baseline"] = base_report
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
