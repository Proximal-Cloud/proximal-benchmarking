"""Shared quality scoring, text normalization, Cohen's kappa, and two-tier paired gating.

Kept dependency-light (Python stdlib + optional jiwer / indic-nlp-library) so every
benchmark venv and unit test can import it cleanly.
"""
from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from common import edit_distance

# Indic Unicode digit ranges mapped to ASCII 0-9 for optional Indic-normalized comparisons.
_INDIC_DIGIT_MAP = str.maketrans(
    "०१२३४५६७८९"   # Devanagari (hi, mr)
    "೦೧೨೩೪೫೬೭೮೯"   # Kannada (kn)
    "௦௧௨௩௪௫௬௭௮௯"   # Tamil (ta)
    "౦౧౨౩౪౫౬౭౮౯",  # Telugu (te)
    "0123456789" * 4,
)

_INDIC_NORMALIZERS: dict[str, object] = {}


def load_jsonl(path: str | Path) -> list[dict]:
    """Read a UTF-8 JSON Lines file into a list of dicts, ignoring blank lines."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict]) -> Path:
    """Write a sequence of dicts as UTF-8 JSON Lines, creating parent directories if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return p


def strip_markdown(text: str) -> str:
    """Remove common Markdown formatting while keeping readable content."""
    s = text or ""
    # Fenced code blocks -> keep inner text
    s = re.sub(r"```[^\n]*\n(.*?)```", r"\1", s, flags=re.S)
    # Inline code
    s = re.sub(r"`([^`]+)`", r"\1", s)
    # Images ![alt](url) -> alt, links [label](url) -> label
    s = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    # Headings, blockquotes, list markers
    s = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", s)
    s = re.sub(r"(?m)^\s{0,3}>\s?", "", s)
    s = re.sub(r"(?m)^\s*[-*+]\s+", "", s)
    # Table pipes and separator rows
    s = re.sub(r"(?m)^\s*\|?(?:\s*:?-+:?\s*\|)+\s*$", "", s)
    s = s.replace("|", " ")
    # Bold / italic / strikethrough markers
    s = re.sub(r"(\*\*|__|\*|_|~~)", "", s)
    # HTML tags sometimes emitted in OCR markdown tables
    s = re.sub(r"<[^>]+>", " ", s)
    return s


def indic_normalize(text: str, lang: str) -> str:
    """Normalize Indic text via indic-nlp-library when available, else NFC + ZWJ/ZWNJ/digit folding."""
    s = unicodedata.normalize("NFC", text or "")
    if lang and lang != "en":
        norm = _INDIC_NORMALIZERS.get(lang)
        if norm is None:
            try:
                from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

                norm = IndicNormalizerFactory().get_normalizer(lang)
            except Exception:
                norm = False
            _INDIC_NORMALIZERS[lang] = norm
        if norm:
            try:
                s = norm.normalize(s)
            except Exception:
                pass
    # Fold zero-width joiners/non-joiners and Indic script numerals for variant-tolerant scoring.
    s = s.replace("\u200c", "").replace("\u200d", "").translate(_INDIC_DIGIT_MAP)
    return re.sub(r"\s+", " ", s).strip()


def normalize_ocr_text(text: str, *, lang: str = "en", indic_norm: bool = False) -> str:
    """Strip Markdown, apply Unicode NFC, collapse whitespace, and optionally apply Indic normalization."""
    s = strip_markdown(text or "")
    s = unicodedata.normalize("NFC", s)
    if indic_norm:
        s = indic_normalize(s, lang)
    return re.sub(r"\s+", " ", s).strip()


def normalize_asr_text(text: str, *, lang: str = "en") -> str:
    """Normalize ASR/TTS text (lowercase English or Indic-normalize, strip punctuation, collapse spaces)."""
    s = unicodedata.normalize("NFC", text or "")
    if lang == "en":
        s = s.lower()
    else:
        s = indic_normalize(s, lang)
    # Remove Unicode punctuation and danda/double-danda.
    s = "".join(
        " " if (unicodedata.category(ch).startswith("P") or ch in ("।", "॥")) else ch
        for ch in s
    )
    return re.sub(r"\s+", " ", s).strip()


def char_error_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (char_edits, ref_chars) on non-empty normalized strings."""
    ref_chars = list(reference)
    hyp_chars = list(hypothesis)
    return edit_distance(ref_chars, hyp_chars), len(ref_chars)


def word_error_counts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return (word_edits, ref_words)."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    return edit_distance(ref_words, hyp_words), len(ref_words)


def word_f1(reference: str, hypothesis: str) -> float:
    """Order-insensitive multiset word F1."""
    ref_c = Counter(reference.split())
    hyp_c = Counter(hypothesis.split())
    if not ref_c and not hyp_c:
        return 1.0
    if not ref_c or not hyp_c:
        return 0.0
    overlap = sum((ref_c & hyp_c).values())
    precision = overlap / sum(hyp_c.values())
    recall = overlap / sum(ref_c.values())
    return 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)


def cohens_kappa(y_true: list[bool | int | str], y_pred: list[bool | int | str]) -> float | None:
    """Unweighted Cohen's kappa for inter-rater agreement."""
    if len(y_true) != len(y_pred) or not y_true:
        return None
    n = len(y_true)
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    c_true = Counter(y_true)
    c_pred = Counter(y_pred)
    labels = set(c_true) | set(c_pred)
    pe = sum((c_true[lbl] / n) * (c_pred[lbl] / n) for lbl in labels)
    if math.isclose(1.0 - pe, 0.0):
        return 1.0 if math.isclose(po, 1.0) else 0.0
    return (po - pe) / (1.0 - pe)


def paired_bootstrap_ci(
    deltas: list[float],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Paired bootstrap CI for the mean of per-item deltas (candidate - baseline)."""
    n = len(deltas)
    if n == 0:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    mean_val = sum(deltas) / n
    if n == 1:
        return {"n": 1, "mean": mean_val, "ci_low": mean_val, "ci_high": mean_val}
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += deltas[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, int(math.floor(alpha * resamples)))
    hi_idx = min(resamples - 1, int(math.ceil((1.0 - alpha) * resamples)) - 1)
    return {"n": n, "mean": mean_val, "ci_low": means[lo_idx], "ci_high": means[hi_idx]}


def paired_ratio_bootstrap_ci(
    base_num: list[float],
    base_den: list[float],
    cand_num: list[float],
    cand_den: list[float],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    scale: float = 100.0,
) -> dict:
    """Paired bootstrap CI for micro-averaged ratio delta: (sum(cand_num)/sum(cand_den) - sum(base_num)/sum(base_den)) * scale."""
    n = len(base_num)
    if n == 0 or sum(base_den) == 0 or sum(cand_den) == 0:
        return {"n": n, "delta": None, "ci_low": None, "ci_high": None}
    obs = ((sum(cand_num) / sum(cand_den)) - (sum(base_num) / sum(base_den))) * scale
    if n == 1:
        return {"n": 1, "delta": obs, "ci_low": obs, "ci_high": obs}
    rng = random.Random(seed)
    samples = []
    for _ in range(resamples):
        bn = bd = cn = cd = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            bn += base_num[idx]
            bd += base_den[idx]
            cn += cand_num[idx]
            cd += cand_den[idx]
        if bd > 0 and cd > 0:
            samples.append(((cn / cd) - (bn / bd)) * scale)
    if not samples:
        return {"n": n, "delta": obs, "ci_low": obs, "ci_high": obs}
    samples.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, int(math.floor(alpha * len(samples))))
    hi_idx = min(len(samples) - 1, int(math.ceil((1.0 - alpha) * len(samples))) - 1)
    return {"n": n, "delta": obs, "ci_low": samples[lo_idx], "ci_high": samples[hi_idx]}


def evaluate_error_rate_gate(
    paired_items: list[dict],
    *,
    overall_max_delta_pp: float = 0.5,
    per_language_floor_pp: float = 1.5,
    per_language_ci_threshold_pp: float = 0.5,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Two-tier gate for lower-is-better micro error rates (CER / WER in percentage points).

    Each item in `paired_items` must contain:
      language, base_edits, base_total, cand_edits, cand_total
    """
    overall_ci = paired_ratio_bootstrap_ci(
        [x["base_edits"] for x in paired_items],
        [x["base_total"] for x in paired_items],
        [x["cand_edits"] for x in paired_items],
        [x["cand_total"] for x in paired_items],
        resamples=resamples,
        confidence=confidence,
        seed=seed,
        scale=100.0,
    )
    overall_pass = overall_ci["delta"] is not None and overall_ci["delta"] <= overall_max_delta_pp

    by_lang: dict[str, list[dict]] = defaultdict(list)
    for item in paired_items:
        by_lang[item["language"]].append(item)

    lang_results = {}
    failing_langs = []
    for lang, rows in sorted(by_lang.items()):
        ci = paired_ratio_bootstrap_ci(
            [x["base_edits"] for x in rows],
            [x["base_total"] for x in rows],
            [x["cand_edits"] for x in rows],
            [x["cand_total"] for x in rows],
            resamples=resamples,
            confidence=confidence,
            seed=seed,
            scale=100.0,
        )
        delta = ci["delta"]
        ci_low = ci["ci_low"]
        breached_floor = delta is not None and delta > per_language_floor_pp
        confirmed_ci_drop = ci_low is not None and ci_low > per_language_ci_threshold_pp
        passed = delta is not None and not breached_floor and not confirmed_ci_drop
        if not passed:
            failing_langs.append(lang)
        lang_results[lang] = {
            **ci,
            "pass": passed,
            "breached_floor": breached_floor,
            "confirmed_ci_regression": confirmed_ci_drop,
        }

    return {
        "pass": overall_pass and not failing_langs,
        "tier1_overall": {
            **overall_ci,
            "max_delta_pp": overall_max_delta_pp,
            "pass": overall_pass,
        },
        "tier2_per_language": {
            "floor_pp": per_language_floor_pp,
            "ci_threshold_pp": per_language_ci_threshold_pp,
            "failing_languages": failing_langs,
            "languages": lang_results,
        },
    }


def evaluate_retention_gate(
    paired_items: list[dict],
    *,
    overall_min_retention: float = 0.98,
    per_language_min_retention: float = 0.95,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Two-tier gate for higher-is-better scores (accuracy, win-rate, rubric pass rate).

    Each item must contain: language, base_score (0..1), cand_score (0..1).
    Tier 1: overall candidate_mean >= overall_min_retention * baseline_mean.
    Tier 2 (per language): fail only if candidate_mean < per_language_min_retention * baseline_mean
      AND the 95% paired bootstrap CI confirms a negative drop (ci_high < 0), OR candidate drops
      below (per_language_min_retention - 0.05) * baseline_mean (hard safety floor).
    """
    n = len(paired_items)
    if n == 0:
        return {"pass": False, "error": "no paired items"}
    base_mean = sum(x["base_score"] for x in paired_items) / n
    cand_mean = sum(x["cand_score"] for x in paired_items) / n
    retention = (cand_mean / base_mean) if base_mean > 0 else (1.0 if cand_mean >= base_mean else 0.0)
    overall_ci = paired_bootstrap_ci(
        [x["cand_score"] - x["base_score"] for x in paired_items],
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    overall_pass = retention >= overall_min_retention

    by_lang: dict[str, list[dict]] = defaultdict(list)
    for item in paired_items:
        by_lang[item["language"]].append(item)

    hard_floor_retention = max(0.0, per_language_min_retention - 0.05)
    lang_results = {}
    failing_langs = []
    for lang, rows in sorted(by_lang.items()):
        bm = sum(x["base_score"] for x in rows) / len(rows)
        cm = sum(x["cand_score"] for x in rows) / len(rows)
        ret = (cm / bm) if bm > 0 else (1.0 if cm >= bm else 0.0)
        ci = paired_bootstrap_ci(
            [x["cand_score"] - x["base_score"] for x in rows],
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        )
        confirmed_drop = ci["ci_high"] is not None and ci["ci_high"] < 0.0
        breached_hard_floor = ret < hard_floor_retention
        breached_guard = (ret < per_language_min_retention and confirmed_drop) or breached_hard_floor
        passed = not breached_guard
        if not passed:
            failing_langs.append(lang)
        lang_results[lang] = {
            "n": len(rows),
            "baseline_mean": bm,
            "candidate_mean": cm,
            "retention": ret,
            **ci,
            "confirmed_drop": confirmed_drop,
            "breached_hard_floor": breached_hard_floor,
            "pass": passed,
        }

    return {
        "pass": overall_pass and not failing_langs,
        "tier1_overall": {
            "n": n,
            "baseline_mean": base_mean,
            "candidate_mean": cand_mean,
            "retention": retention,
            "min_retention": overall_min_retention,
            **overall_ci,
            "pass": overall_pass,
        },
        "tier2_per_language": {
            "min_retention": per_language_min_retention,
            "hard_floor_retention": hard_floor_retention,
            "failing_languages": failing_langs,
            "languages": lang_results,
        },
    }
