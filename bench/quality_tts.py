#!/usr/bin/env python3
"""TTS quality checker: independent-ASR round-trip CER (min of text/spoken) + waveform diagnostics + two-tier gate.

Combines:
  - Round-trip intelligibility CER/WER from an independent ASR judge (NOT indic-transcribe-core),
    scoring hard cases against both `text` and `spoken` and keeping the lower CER.
  - Optional human FLEURS recogniser floor.
  - Companion waveform diagnostics from `bench/tts_waveform.py` `requests.jsonl`:
    duration ratio vs baseline, audible TTFA, leading silence, and playback stall-free rate.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_entities import matches as entity_matches  # noqa: E402
from common import summarize  # noqa: E402
from quality_common import (  # noqa: E402
    char_error_counts,
    evaluate_error_rate_gate,
    load_jsonl,
    normalize_asr_text,
    word_error_counts,
)


def _index_by_id(rows: list[dict]) -> dict[str, dict]:
    idx = {}
    for r in rows:
        key = r.get("id") or r.get("prompt_id")
        if key:
            idx[str(key)] = r
    return idx


def score_tts(
    manifest: list[dict],
    transcripts: dict[str, dict],
    *,
    waveform_rows: dict[str, dict] | None = None,
    human_floor: dict[str, dict] | None = None,
    split: str | None = None,
) -> dict:
    """Score synthesized TTS outputs using independent-ASR round-trip CER/WER and waveform diagnostics."""
    waveform_rows = waveform_rows or {}
    items_out = []
    by_lang: dict[str, Counter] = defaultdict(Counter)
    by_source: dict[str, Counter] = defaultdict(Counter)
    wave_by_lang: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    overall = Counter()

    for row in manifest:
        if split and row.get("split") != split:
            continue
        item_id = str(row["id"])
        lang = row.get("language", "unknown")
        source = row.get("source", "unknown")
        tr = transcripts.get(item_id)
        if tr is None:
            items_out.append({"id": item_id, "language": lang, "source": source, "missing": True})
            continue
        hyp_raw = str(tr.get("transcript") if tr.get("transcript") is not None else tr.get("hypothesis", ""))
        hyp_norm = normalize_asr_text(hyp_raw, lang=lang)

        # Hard cases provide both written `text` and verbalized `spoken`; keep the lower CER.
        written = str(row.get("input") or row.get("text") or row.get("reference") or "")
        spoken = row.get("spoken")
        candidates = [("text", normalize_asr_text(written, lang=lang))]
        if spoken:
            candidates.append(("spoken", normalize_asr_text(str(spoken), lang=lang)))

        best = None
        for form_name, ref_norm in candidates:
            c_ed, c_ref = char_error_counts(ref_norm.replace(" ", ""), hyp_norm.replace(" ", ""))
            w_ed, w_ref = word_error_counts(ref_norm, hyp_norm)
            cer_val = (c_ed / c_ref) if c_ref else 0.0
            cand_tuple = (cer_val, c_ed, c_ref, w_ed, w_ref, form_name)
            if best is None or cand_tuple[0] < best[0]:
                best = cand_tuple
        cer_val, c_ed, c_ref, w_ed, w_ref, matched_form = best

        entities = row.get("entities") or []
        ent_ok = sum(entity_matches(entities, hyp_raw)) if entities else 0
        ent_tot = len(entities)

        wf = waveform_rows.get(item_id) or {}
        dur_s = wf.get("audio_s") if wf.get("audio_s") is not None else wf.get("duration_s")
        ttfa_s = wf.get("audible_onset_s") if wf.get("audible_onset_s") is not None else wf.get("first_audio_s")
        silence_s = wf.get("leading_silence_s")
        stalls = wf.get("stalls")
        stall_free = (stalls == 0) if stalls is not None else None

        if dur_s is not None:
            wave_by_lang[lang]["audio_s"].append(float(dur_s))
        if ttfa_s is not None:
            wave_by_lang[lang]["audible_ttfa_s"].append(float(ttfa_s))
        if silence_s is not None:
            wave_by_lang[lang]["leading_silence_s"].append(float(silence_s))
        if stall_free is not None:
            wave_by_lang[lang]["stall_free"].append(1.0 if stall_free else 0.0)

        rec = {
            "id": item_id,
            "language": lang,
            "source": source,
            "split": row.get("split"),
            "bucket": row.get("bucket"),
            "matched_form": matched_form,
            "char_edits": c_ed,
            "ref_chars": c_ref,
            "cer": cer_val,
            "word_edits": w_ed,
            "ref_words": w_ref,
            "wer": (w_ed / w_ref) if w_ref else 0.0,
            "entity_correct": ent_ok,
            "entity_total": ent_tot,
            "audio_s": dur_s,
            "audible_ttfa_s": ttfa_s,
            "leading_silence_s": silence_s,
            "stall_free": stall_free,
        }
        items_out.append(rec)

        delta = Counter(
            scored=1,
            char_edits=c_ed,
            ref_chars=c_ref,
            word_edits=w_ed,
            ref_words=w_ref,
            entity_correct=ent_ok,
            entity_total=ent_tot,
        )
        overall.update(delta)
        by_lang[lang].update(delta)
        by_source[source].update(delta)

    def summarize_group(c: Counter, lang_key: str | None = None) -> dict:
        out = {
            "scored": c["scored"],
            "roundtrip_cer": (c["char_edits"] / c["ref_chars"]) if c["ref_chars"] else None,
            "roundtrip_wer": (c["word_edits"] / c["ref_words"]) if c["ref_words"] else None,
        }
        if c["entity_total"]:
            out["entity_accuracy"] = c["entity_correct"] / c["entity_total"]
        if lang_key and lang_key in wave_by_lang:
            wb = wave_by_lang[lang_key]
            if wb["audible_ttfa_s"]:
                out["audible_ttfa_s"] = summarize(wb["audible_ttfa_s"])
            if wb["leading_silence_s"]:
                out["leading_silence_s"] = summarize(wb["leading_silence_s"])
            if wb["stall_free"]:
                out["stall_free_rate"] = sum(wb["stall_free"]) / len(wb["stall_free"])
        if human_floor and lang_key and lang_key in human_floor:
            out["human_recogniser_floor_cer"] = human_floor[lang_key].get("cer")
        return out

    all_ttfa = [v for wb in wave_by_lang.values() for v in wb["audible_ttfa_s"]]
    all_sil = [v for wb in wave_by_lang.values() for v in wb["leading_silence_s"]]
    all_sf = [v for wb in wave_by_lang.values() for v in wb["stall_free"]]
    overall_summary = summarize_group(overall)
    if all_ttfa:
        overall_summary["audible_ttfa_s"] = summarize(all_ttfa)
    if all_sil:
        overall_summary["leading_silence_s"] = summarize(all_sil)
    if all_sf:
        overall_summary["stall_free_rate"] = sum(all_sf) / len(all_sf)

    return {
        "modality": "tts",
        "split": split or "all",
        "overall": overall_summary,
        "by_language": {k: summarize_group(v, k) for k, v in sorted(by_lang.items())},
        "by_source": {k: summarize_group(v) for k, v in sorted(by_source.items())},
        "items": items_out,
    }


def compare_tts(
    baseline_report: dict,
    candidate_report: dict,
    *,
    overall_max_delta_pp: float = 0.5,
    per_language_floor_pp: float = 1.5,
    per_language_ci_threshold_pp: float = 0.5,
    max_stall_drop: float = 0.02,
    duration_ratio_bounds: tuple[float, float] = (0.85, 1.15),
    resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Run two-tier round-trip CER gating plus duration-ratio and playback-stall checks vs. baseline."""
    base_by_id = {x["id"]: x for x in baseline_report["items"] if not x.get("missing")}
    paired = []
    dur_ratios = []
    base_sf, cand_sf = [], []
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
        if base.get("audio_s") and cand.get("audio_s") and base["audio_s"] > 0:
            dur_ratios.append(cand["audio_s"] / base["audio_s"])
        if base.get("stall_free") is not None and cand.get("stall_free") is not None:
            base_sf.append(1.0 if base["stall_free"] else 0.0)
            cand_sf.append(1.0 if cand["stall_free"] else 0.0)

    cer_gate = evaluate_error_rate_gate(
        paired,
        overall_max_delta_pp=overall_max_delta_pp,
        per_language_floor_pp=per_language_floor_pp,
        per_language_ci_threshold_pp=per_language_ci_threshold_pp,
        resamples=resamples,
        seed=seed,
    )
    waveform_checks = {"duration_ratio": summarize(dur_ratios) if dur_ratios else None}
    waveform_pass = True
    if dur_ratios:
        med = waveform_checks["duration_ratio"]["p50"]
        lo, hi = duration_ratio_bounds
        waveform_checks["duration_ratio_pass"] = lo <= med <= hi
        waveform_pass = waveform_pass and waveform_checks["duration_ratio_pass"]
    if base_sf and cand_sf:
        delta_sf = (sum(cand_sf) / len(cand_sf)) - (sum(base_sf) / len(base_sf))
        waveform_checks["stall_free_delta"] = delta_sf
        waveform_checks["stall_free_pass"] = delta_sf >= -max_stall_drop
        waveform_pass = waveform_pass and waveform_checks["stall_free_pass"]

    return {
        "pass": cer_gate["pass"] and waveform_pass,
        "roundtrip_cer_gate": cer_gate,
        "waveform_diagnostics": waveform_checks,
    }


def main():
    """CLI entry point: score TTS transcripts/waveforms and optionally gate against a baseline run."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path, help="TTS manifest.jsonl")
    ap.add_argument("transcripts", type=Path, help="Independent-ASR transcripts JSONL for candidate")
    ap.add_argument("--waveform", type=Path, default=None, help="Candidate tts_waveform.py requests.jsonl")
    ap.add_argument("--baseline-transcripts", type=Path, default=None)
    ap.add_argument("--baseline-waveform", type=Path, default=None)
    ap.add_argument("--human-floor", type=Path, default=None, help="Optional JSON mapping lang -> {cer: ...}")
    ap.add_argument("--split", choices=["measure", "confirm"], default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    manifest = load_jsonl(a.manifest)
    floor = json.loads(a.human_floor.read_text(encoding="utf-8")) if a.human_floor else None
    cand = score_tts(
        manifest,
        _index_by_id(load_jsonl(a.transcripts)),
        waveform_rows=_index_by_id(load_jsonl(a.waveform)) if a.waveform else None,
        human_floor=floor,
        split=a.split,
    )
    result = {"candidate": cand}
    exit_code = 0
    if a.baseline_transcripts:
        base = score_tts(
            manifest,
            _index_by_id(load_jsonl(a.baseline_transcripts)),
            waveform_rows=_index_by_id(load_jsonl(a.baseline_waveform)) if a.baseline_waveform else None,
            human_floor=floor,
            split=a.split,
        )
        gate = compare_tts(base, cand)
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
