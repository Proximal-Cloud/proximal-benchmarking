#!/usr/bin/env python3
"""OCR quality checker (CER, WER, Word F1 + block-level IoU & IndicOCR artifact diagnostics).

Reads a frozen OCR manifest.jsonl (or refs dir) and model predictions JSONL, reports
per-item, per-language, per-source, and overall scores, and runs two-tier paired gating
against a baseline run.

Prediction JSONL row format (supports both custom predictions and bench/ocr_bench.py):
  {"id": "...", "markdown": "...", "blocks": [...]}   # blocks optional, used for IoU scoring
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocr_workload import markdown_artifacts, text_score  # noqa: E402
from quality_common import (  # noqa: E402
    char_error_counts,
    evaluate_error_rate_gate,
    load_jsonl,
    normalize_ocr_text,
    word_error_counts,
    word_f1,
)


def indicpages_to_omnidoc_ref(layout: dict) -> dict:
    """Adapt Bodhan indicpages ground-truth JSON (`blocks` with `bbox_xyxy`) to `text_score` format."""
    if "layout_dets" in layout:
        return layout
    dets = []
    for block in layout.get("blocks") or []:
        text = (block.get("text") or "").strip()
        bbox = block.get("bbox_xyxy")
        if not text or not bbox or len(bbox) != 4:
            continue
        x0, y0, x1, y1 = bbox
        dets.append(
            {
                "category_type": "text_block",
                "ignore": False,
                "text": text,
                "poly": [x0, y0, x1, y0, x1, y1, x0, y1],
            }
        )
    return {"layout_dets": dets}


def _load_reference_text(item: dict, base_dir: Path | None) -> str:
    if item.get("reference_text") is not None:
        return str(item["reference_text"])
    ref = item.get("reference")
    if ref is None:
        return ""
    if base_dir is not None:
        p = Path(ref) if Path(ref).is_absolute() else base_dir / ref
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    return str(ref)


def _load_layout_ref(item: dict, base_dir: Path | None) -> dict | None:
    if isinstance(item.get("layout_ref"), dict):
        return item["layout_ref"]
    layout_path = item.get("layout_path")
    if not layout_path or base_dir is None:
        return None
    p = Path(layout_path) if Path(layout_path).is_absolute() else base_dir / layout_path
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def score_ocr(
    manifest: list[dict],
    predictions: dict[str, dict],
    *,
    base_dir: Path | None = None,
    split: str | None = None,
) -> dict:
    """Score OCR predictions against a manifest: CER (raw + Indic-normalized), WER, Word F1, IoU, and artifacts."""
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
        ref_raw = _load_reference_text(row, base_dir)
        pred = predictions.get(item_id)
        if pred is None:
            items_out.append({"id": item_id, "language": lang, "source": source, "missing": True})
            continue
        hyp_raw = str(pred.get("markdown") if pred.get("markdown") is not None else pred.get("text", ""))

        ref_plain = normalize_ocr_text(ref_raw, lang=lang, indic_norm=False)
        hyp_plain = normalize_ocr_text(hyp_raw, lang=lang, indic_norm=False)
        c_ed, c_ref = char_error_counts(ref_plain, hyp_plain)
        w_ed, w_ref = word_error_counts(ref_plain, hyp_plain)
        wf1 = word_f1(ref_plain, hyp_plain)

        ref_ind = normalize_ocr_text(ref_raw, lang=lang, indic_norm=True)
        hyp_ind = normalize_ocr_text(hyp_raw, lang=lang, indic_norm=True)
        ci_ed, ci_ref = char_error_counts(ref_ind, hyp_ind)

        artifacts = markdown_artifacts(hyp_raw)
        layout_diag = None
        layout_ref = _load_layout_ref(row, base_dir)
        if layout_ref is not None and isinstance(pred.get("blocks"), list):
            layout_diag = text_score(indicpages_to_omnidoc_ref(layout_ref), {"blocks": pred["blocks"]})

        rec = {
            "id": item_id,
            "language": lang,
            "source": source,
            "split": row.get("split"),
            "bucket": row.get("bucket"),
            "char_edits": c_ed,
            "ref_chars": c_ref,
            "cer": (c_ed / c_ref) if c_ref else 0.0,
            "indic_char_edits": ci_ed,
            "indic_ref_chars": ci_ref,
            "indic_cer": (ci_ed / ci_ref) if ci_ref else 0.0,
            "word_edits": w_ed,
            "ref_words": w_ref,
            "wer": (w_ed / w_ref) if w_ref else 0.0,
            "word_f1": wf1,
            "artifacts": artifacts,
            "layout_iou": layout_diag,
        }
        items_out.append(rec)

        delta = Counter(
            scored=1,
            char_edits=c_ed,
            ref_chars=c_ref,
            indic_char_edits=ci_ed,
            indic_ref_chars=ci_ref,
            word_edits=w_ed,
            ref_words=w_ref,
            word_f1_sum=wf1,
            visible_boundary_markers=artifacts["visible_boundary_markers"],
            max_punct_run_ge8=int(artifacts["longest_symbol_run"] >= 8),
        )
        if layout_diag:
            delta.update(
                layout_pages=1,
                layout_ref_regions=layout_diag["reference_regions"],
                layout_matched_regions=layout_diag["matched_regions"],
                layout_char_edits=layout_diag["character_edits"],
                layout_ref_chars=layout_diag["reference_chars"],
            )
        overall.update(delta)
        by_lang[lang].update(delta)
        by_source[source].update(delta)

    def summarize_group(c: Counter) -> dict:
        n = c["scored"]
        out = {
            "scored": n,
            "cer": (c["char_edits"] / c["ref_chars"]) if c["ref_chars"] else None,
            "indic_cer": (c["indic_char_edits"] / c["indic_ref_chars"]) if c["indic_ref_chars"] else None,
            "wer": (c["word_edits"] / c["ref_words"]) if c["ref_words"] else None,
            "word_f1": (c["word_f1_sum"] / n) if n else None,
            "visible_boundary_markers": c["visible_boundary_markers"],
            "pages_with_punct_loop": c["max_punct_run_ge8"],
        }
        if c["layout_pages"]:
            out["layout_region_match_rate"] = (
                c["layout_matched_regions"] / c["layout_ref_regions"] if c["layout_ref_regions"] else None
            )
            out["layout_region_cer"] = (
                c["layout_char_edits"] / c["layout_ref_chars"] if c["layout_ref_chars"] else None
            )
        return out

    return {
        "modality": "ocr",
        "split": split or "all",
        "overall": summarize_group(overall),
        "by_language": {k: summarize_group(v) for k, v in sorted(by_lang.items())},
        "by_source": {k: summarize_group(v) for k, v in sorted(by_source.items())},
        "items": items_out,
    }


def compare_ocr(
    baseline_report: dict,
    candidate_report: dict,
    *,
    overall_max_delta_pp: float = 0.5,
    per_language_floor_pp: float = 1.5,
    per_language_ci_threshold_pp: float = 0.5,
    resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Run two-tier paired CER gating comparing a candidate OCR report against a baseline report."""
    base_by_id = {x["id"]: x for x in baseline_report["items"] if not x.get("missing")}
    paired = []
    for cand in candidate_report["items"]:
        if cand.get("missing") or cand["id"] not in base_by_id:
            continue
        base = base_by_id[cand["id"]]
        paired.append(
            {
                "id": cand["id"],
                "language": cand["language"],
                "base_edits": base["char_edits"],
                "base_total": base["ref_chars"],
                "cand_edits": cand["char_edits"],
                "cand_total": cand["ref_chars"],
            }
        )
    return evaluate_error_rate_gate(
        paired,
        overall_max_delta_pp=overall_max_delta_pp,
        per_language_floor_pp=per_language_floor_pp,
        per_language_ci_threshold_pp=per_language_ci_threshold_pp,
        resamples=resamples,
        seed=seed,
    )


def _index_predictions(path: Path) -> dict[str, dict]:
    out = {}
    for row in load_jsonl(path):
        key = str(row.get("id") or row.get("page_id"))
        out[key] = row
    return out


def main():
    """CLI entry point: score OCR predictions and optionally enforce two-tier gating against a baseline."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="OCR manifest.jsonl")
    ap.add_argument("predictions", type=Path, help="Candidate predictions JSONL")
    ap.add_argument("--baseline", type=Path, default=None, help="Baseline predictions JSONL for two-tier gating")
    ap.add_argument("--base-dir", type=Path, default=None, help="Root dir for relative reference/layout paths")
    ap.add_argument("--split", choices=["measure", "confirm"], default=None)
    ap.add_argument("--overall-max-delta-pp", type=float, default=0.5)
    ap.add_argument("--per-language-floor-pp", type=float, default=1.5)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    base_dir = a.base_dir or a.manifest.parent
    manifest = load_jsonl(a.manifest)
    cand_report = score_ocr(manifest, _index_predictions(a.predictions), base_dir=base_dir, split=a.split)
    result = {"candidate": cand_report}
    exit_code = 0
    if a.baseline:
        base_report = score_ocr(manifest, _index_predictions(a.baseline), base_dir=base_dir, split=a.split)
        gate = compare_ocr(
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
