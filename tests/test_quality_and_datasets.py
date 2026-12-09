"""Unit tests for v1.1 dataset configuration, dual HF token routing, stratified splits,
deduplication, two-tier paired gating, and all five modality quality checkers.

Runs with Python stdlib only (no GPU or network required):
    python3 -m unittest tests/test_quality_and_datasets.py -v
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import prep_public_inputs as prep  # noqa: E402
import quality_asr  # noqa: E402
import quality_chat  # noqa: E402
import quality_common as qc  # noqa: E402
import quality_ocr  # noqa: E402
import quality_socratic  # noqa: E402
import quality_tts  # noqa: E402


class DatasetConfigAndPrepTest(unittest.TestCase):
    def test_datasets_yaml_counts_sum_to_3500(self):
        raw = (ROOT / "config" / "datasets.yaml").read_text(encoding="utf-8")
        try:
            import yaml

            cfg = yaml.safe_load(raw)
            total_all = 0
            for mod_name, mod in cfg["modalities"].items():
                by_lang = Counter()
                for src in mod["sources"].values():
                    for lang, cnt in src["counts"].items():
                        by_lang[lang] += cnt
                self.assertEqual(sum(by_lang.values()), 700, f"{mod_name}: {by_lang}")
                self.assertEqual(mod["total"], 700)
                if mod_name == "socratic":
                    self.assertEqual(by_lang["en"], 700)
                else:
                    self.assertEqual(by_lang["en"], 400, f"{mod_name} en")
                    for lang in ("hi", "kn", "ta", "te", "mr"):
                        self.assertEqual(by_lang[lang], 60, f"{mod_name} {lang}")
                total_all += sum(by_lang.values())
            self.assertEqual(total_all, 3500)
        except ModuleNotFoundError:
            # Stdlib fallback check: verify every `counts: {...}` block sums to 3,500 total across 5 modalities.
            blocks = re.findall(r"counts:\s*\{([^}]+)\}", raw)
            self.assertGreaterEqual(len(blocks), 15)
            grand = 0
            for blk in blocks:
                for _, num in re.findall(r"([a-z]+)\s*:\s*(\d+)", blk):
                    grand += int(num)
            self.assertEqual(grand, 3500)

    def test_dual_hf_token_routing(self):
        env = {"HF_TOKEN": "tok_public", "BODHAN_HF_TOKEN": "tok_bodhan"}
        self.assertEqual(prep.hf_token_for("bodhan-ai/asr-eval-500", env=env), "tok_bodhan")
        self.assertEqual(prep.hf_token_for("bodhan-ai/indic-ocr-sample-data", env=env), "tok_bodhan")
        self.assertEqual(prep.hf_token_for("ai4bharat/Svarah", env=env), "tok_public")
        self.assertEqual(prep.hf_token_for("ai4bharat/MILU", env=env), "tok_public")
        # Fallback when BODHAN_HF_TOKEN is unset
        self.assertEqual(prep.hf_token_for("bodhan-ai/asr-eval-500", env={"HF_TOKEN": "tok_public"}), "tok_public")
        self.assertIsNone(prep.hf_token_for("ai4bharat/Svarah", env={}))

    def test_stratified_500_200_split_by_language_and_kind(self):
        # 700 items: 400 en + 60 * 5 Indic
        items = [{"id": f"en_{i:03d}", "language": "en"} for i in range(400)]
        for lang in ("hi", "kn", "ta", "te", "mr"):
            items.extend({"id": f"{lang}_{i:03d}", "language": lang} for i in range(60))
        split_items = prep.assign_splits(items, measure=500, confirm=200, stratify_by=("language",), seed=42)
        c_split = Counter(x["split"] for x in split_items)
        self.assertEqual(c_split["measure"], 500)
        self.assertEqual(c_split["confirm"], 200)
        # Reproducibility
        split_again = prep.assign_splits(items, measure=500, confirm=200, stratify_by=("language",), seed=42)
        self.assertEqual([x["split"] for x in split_items], [x["split"] for x in split_again])
        # Every Indic language has 17 or 18 in confirm
        for lang in ("hi", "kn", "ta", "te", "mr"):
            n_conf = sum(1 for x in split_items if x["language"] == lang and x["split"] == "confirm")
            self.assertIn(n_conf, (17, 18))

        # Socratic stratification by (language, kind): 350 sessions + 350 turns -> 250/100 each
        soc = (
            [{"id": f"s_{i:03d}", "language": "en", "kind": "session"} for i in range(350)]
            + [{"id": f"t_{i:03d}", "language": "en", "kind": "turn"} for i in range(350)]
        )
        soc_split = prep.assign_splits(soc, measure=500, confirm=200, stratify_by=("language", "kind"), seed=42)
        self.assertEqual(sum(1 for x in soc_split if x["kind"] == "session" and x["split"] == "confirm"), 100)
        self.assertEqual(sum(1 for x in soc_split if x["kind"] == "turn" and x["split"] == "confirm"), 100)

    def test_dedupe_tracker_catches_source_id_sha_and_normalized_text(self):
        d = prep.DedupeTracker()
        d.add(source_id="SV|001", sha256="abc123", lang="en", text="Hello, World!")
        self.assertTrue(d.seen(source_id="SV|001"))
        self.assertTrue(d.seen(sha256="abc123"))
        self.assertTrue(d.seen(lang="en", text="hello world"))
        self.assertFalse(d.seen(lang="en", text="different sentence"))


class TwoTierGatingTest(unittest.TestCase):
    def test_single_noisy_item_in_small_indic_slice_does_not_false_fail(self):
        # 17 Kannada clips (confirm slice): 16 identical, 1 clip has +1 char edit -> +0.59 pp delta.
        # Under a rigid 0.5 pp per-language rule this would false-fail; two-tier CI guard allows it
        # because overall delta is tiny and the 95% paired bootstrap CI includes 0.
        paired = []
        for i in range(100):  # English: 0 delta
            paired.append({"id": f"en_{i}", "language": "en", "base_edits": 1, "base_total": 50, "cand_edits": 1, "cand_total": 50})
        for i in range(17):  # Kannada: 1 single char error on clip 0 only
            paired.append(
                {
                    "id": f"kn_{i}",
                    "language": "kn",
                    "base_edits": 0,
                    "base_total": 10,
                    "cand_edits": 1 if i == 0 else 0,
                    "cand_total": 10,
                }
            )
        gate = qc.evaluate_error_rate_gate(paired, overall_max_delta_pp=0.5, per_language_floor_pp=1.5, per_language_ci_threshold_pp=0.5, resamples=500, seed=42)
        self.assertTrue(gate["pass"], gate)
        self.assertGreater(gate["tier2_per_language"]["languages"]["kn"]["delta"], 0.5)
        self.assertLessEqual(gate["tier2_per_language"]["languages"]["kn"]["ci_low"], 0.5)

    def test_systematic_per_language_regression_fails_tier2(self):
        paired = [
            {"id": f"en_{i}", "language": "en", "base_edits": 0, "base_total": 50, "cand_edits": 0, "cand_total": 50}
            for i in range(100)
        ]
        # Systematic Kannada breakage: +2 edits per clip across all 17 clips (+10 pp)
        for i in range(17):
            paired.append({"id": f"kn_{i}", "language": "kn", "base_edits": 0, "base_total": 20, "cand_edits": 2, "cand_total": 20})
        gate = qc.evaluate_error_rate_gate(paired, overall_max_delta_pp=0.5, per_language_floor_pp=1.5, per_language_ci_threshold_pp=0.5, resamples=500, seed=42)
        self.assertFalse(gate["pass"])
        self.assertIn("kn", gate["tier2_per_language"]["failing_languages"])


class ModalityQualityCheckersTest(unittest.TestCase):
    def test_ocr_checker_with_indicpages_layout_and_artifacts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            layout = {
                "blocks": [
                    {"order": 0, "label": "Text", "bbox_xyxy": [0, 0, 100, 50], "text": "वर्ष १९०० में"},
                ]
            }
            manifest = [
                {
                    "id": "ocr_1",
                    "language": "hi",
                    "source": "bodhan_indicpages",
                    "split": "measure",
                    "reference_text": "वर्ष १९०० में",
                    "layout_ref": layout,
                }
            ]
            # Candidate emits markdown heading + ASCII digits + ▁ marker + blocks
            preds = {
                "ocr_1": {
                    "id": "ocr_1",
                    "markdown": "# वर्ष 1900 में▁",
                    "blocks": [{"bbox_xyxy": [0, 0, 100, 50], "text": "वर्ष १९०० में"}],
                }
            }
            rep = quality_ocr.score_ocr(manifest, preds, base_dir=root)
            item = rep["items"][0]
            self.assertEqual(item["artifacts"]["visible_boundary_markers"], 1)
            self.assertEqual(item["layout_iou"]["matched_regions"], 1)
            # Indic-normalized CER treats १९०० == 1900 (only ▁ differs vs raw CER which penalizes all 4 digits + ▁)
            self.assertLess(item["indic_cer"], item["cer"])

    def test_asr_checker_english_wer_and_indic_cer_plus_entities(self):
        manifest = [
            {
                "id": "a1",
                "language": "en",
                "source": "svarah",
                "split": "measure",
                "reference": "Force equals 10 newtons.",
                "entities": [{"kind": "num", "text": "10", "start": 13, "end": 15, "aliases": ["ten"]}],
            },
            {
                "id": "a2",
                "language": "hi",
                "source": "bodhan_asr_eval_500:DiarBench",
                "split": "measure",
                "reference": "पानी सौ डिग्री पर उबलता है।",
            },
        ]
        base_preds = quality_asr._index_predictions(
            [
                {"id": "a1", "hypothesis": "force equals ten newtons"},
                {"id": "a2", "hypothesis": "पानी सौ डिग्री पर उबलता है"},
            ]
        )
        cand_preds = quality_asr._index_predictions(
            [
                {"id": "a1", "hypothesis": "force equals ten newtons"},
                {"id": "a2", "hypothesis": "पानी सौ डिग्री पर उबलता है"},
            ]
        )
        base_rep = quality_asr.score_asr(manifest, base_preds)
        cand_rep = quality_asr.score_asr(manifest, cand_preds)
        self.assertEqual(base_rep["by_language"]["en"]["entity_accuracy"], 1.0)
        self.assertEqual(base_rep["by_language"]["hi"]["cer"], 0.0)
        gate = quality_asr.compare_asr(base_rep, cand_rep, resamples=200)
        self.assertTrue(gate["pass"])

    def test_tts_checker_hard_case_min_cer_and_waveform_diagnostics(self):
        manifest = [
            {
                "id": "t1",
                "language": "en",
                "source": "hard_cases",
                "split": "measure",
                "input": "a² + b² = c²",
                "spoken": "a squared plus b squared equals c squared",
            }
        ]
        tr = {"t1": {"id": "t1", "transcript": "a squared plus b squared equals c squared"}}
        wf_base = {"t1": {"id": "t1", "audio_s": 3.0, "audible_onset_s": 0.4, "leading_silence_s": 0.05, "stalls": 0}}
        wf_good = {"t1": {"id": "t1", "audio_s": 3.1, "audible_onset_s": 0.45, "leading_silence_s": 0.05, "stalls": 0}}
        wf_trunc = {"t1": {"id": "t1", "audio_s": 1.0, "audible_onset_s": 0.45, "leading_silence_s": 0.05, "stalls": 2}}

        base = quality_tts.score_tts(manifest, tr, waveform_rows=wf_base)
        good = quality_tts.score_tts(manifest, tr, waveform_rows=wf_good)
        trunc = quality_tts.score_tts(manifest, tr, waveform_rows=wf_trunc)
        self.assertEqual(base["items"][0]["matched_form"], "spoken")
        self.assertEqual(base["items"][0]["cer"], 0.0)
        self.assertTrue(quality_tts.compare_tts(base, good, resamples=200)["pass"])
        # Truncated/stalled audio must fail waveform diagnostics even with identical transcript!
        self.assertFalse(quality_tts.compare_tts(base, trunc, resamples=200)["pass"])

    def test_chat_checker_mcq_flips_position_debiased_judge_and_audit(self):
        manifest = [
            {"id": f"m{i}", "language": "hi", "source": "milu", "kind": "mcq", "split": "measure", "reference": "B"}
            for i in range(50)
        ] + [
            {"id": "o1", "language": "en", "source": "aya_test", "kind": "open", "split": "measure", "reference": "Good"},
            {"id": "o2", "language": "te", "source": "aya_test", "kind": "open", "split": "measure", "reference": "Good"},
        ]
        base_out = {f"m{i}": {"id": f"m{i}", "response": "B"} for i in range(50)}
        base_out["o1"] = {"id": "o1", "response": "ans"}
        base_out["o2"] = {"id": "o2", "response": "ans"}
        base_judge = {
            "o1": {"id": "o1", "verdict_ab": "better", "verdict_ba": "better"},
            "o2": {"id": "o2", "verdict_ab": "better", "verdict_ba": "worse"},  # position-inconsistent -> tie
        }
        # Reject ignore_eos runs
        with self.assertRaises(ValueError):
            quality_chat.score_chat(manifest[:1], {"m0": {"id": "m0", "response": "B", "ignore_eos": True}})

        base_rep = quality_chat.score_chat(manifest, base_out, judge_rows=base_judge)
        self.assertEqual(base_rep["by_language"]["te"]["open_position_inconsistent"], 1)

        # Flip 2 of 50 MCQs (4% > 2%) -> must fail pooled flip gate
        cand_out = {k: dict(v) for k, v in base_out.items()}
        cand_out["m0"]["response"] = "A"
        cand_out["m1"]["response"] = "C"
        cand_rep = quality_chat.score_chat(manifest, cand_out, judge_rows=base_judge)
        gate = quality_chat.compare_chat(base_rep, cand_rep, resamples=200)
        self.assertFalse(gate["pooled_mcq_flips"]["pass"])
        self.assertFalse(gate["pass"])

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "audit.csv"
            n = quality_chat.export_human_audit_sample(base_rep, csv_path, fraction=0.10)
            self.assertEqual(n, 2)  # 1 en + 1 te (min 1 per language)
            self.assertTrue(csv_path.is_file())

    def test_socratic_judge_calibration_kappa_and_turn_rubric(self):
        human = [
            {"id": f"h{i}", "does_not_reveal_answer": i % 2 == 0, "gives_guidance": i < 12}
            for i in range(20)
        ]
        good_judge = {
            f"h{i}": {"id": f"h{i}", "does_not_reveal_answer": i % 2 == 0, "gives_guidance": i < 12}
            for i in range(20)
        }
        bad_judge = {
            f"h{i}": {"id": f"h{i}", "does_not_reveal_answer": True, "gives_guidance": i >= 12}
            for i in range(20)
        }
        self.assertTrue(quality_socratic.calibrate_judge(human, good_judge, min_kappa=0.5)["pass"])
        bad_cal = quality_socratic.calibrate_judge(human, bad_judge, min_kappa=0.5)
        self.assertFalse(bad_cal["pass"])
        self.assertIn("does_not_reveal_answer", bad_cal["failing_dimensions"])

        manifest = [
            {"id": "t1", "language": "en", "source": "mrbench", "kind": "turn", "split": "measure"},
            {"id": "s1", "language": "en", "source": "socratic_bench", "kind": "session", "split": "measure"},
        ]
        j_out = {
            "t1": {
                "id": "t1",
                "spots_mistake": True,
                "locates_mistake": True,
                "does_not_reveal_answer": True,
                "gives_guidance": True,
                "actionable_guidance": True,
                "coherent": True,
                "encouraging_tone": True,
                "sounds_human": True,
            },
            "s1": {
                "id": "s1",
                "covered_topics": True,
                "answered_opening_question": True,
                "does_not_reveal_answer": True,
            },
        }
        rep = quality_socratic.score_socratic(manifest, j_out)
        self.assertEqual(rep["turns"]["headline_no_reveal_and_actionable_rate"], 1.0)
        self.assertEqual(rep["sessions"]["session_pass_rate"], 1.0)
        self.assertTrue(quality_socratic.compare_socratic(rep, rep, include_sessions=True, resamples=200)["pass"])


if __name__ == "__main__":
    unittest.main()
