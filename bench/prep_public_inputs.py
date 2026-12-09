#!/usr/bin/env python3
"""Build frozen v1.1 benchmark datasets and manifests across OCR, ASR, TTS, Chatbot, and Socratic.

Driven by config/datasets.yaml (3,500 items total: 700 per modality, stratified into
500 `measure` + 200 `confirm`), plus the optional `asr_long` side track (> 30 s clips
from bodhan-ai/asr-eval-500).

Dual Hugging Face token support (never commit tokens to git):
  HF_TOKEN         default token for public gated repos (Svarah, IndicVoices, MILU)
  BODHAN_HF_TOKEN  optional token for private Bodhan datasets
                   (bodhan-ai/asr-eval-500, bodhan-ai/indic-ocr-sample-data);
                   falls back to HF_TOKEN if unset.

Licences: internal benchmarking only. Do not redistribute, train on, or ship these files.
SOURCES.md in the output directory records every source and licence.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import tarfile
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_yaml
from quality_common import normalize_asr_text, write_jsonl

UA = "TokenFactoryBench/1.1 (benchmark input prep; contact via huggingface account)"
CSV_LIMIT = sys.maxsize
csv.field_size_limit(min(CSV_LIMIT, 2 ** 31 - 1))

BODHAN_PRIVATE_REPOS = {
    "bodhan-ai/asr-eval-500",
    "bodhan-ai/indic-ocr-sample-data",
}

# Default speaker names for bodhan-ai/indic-speak.
# indic-speak's prompt contract (<|speaker>{speaker}<speaker|>) requires a real trained
# voice name; bench/tts_bench.py and bench/tts_waveform.py pass column 2 of texts.tsv
# straight through to the model. en/hi/kn match the verified speakers in bench/tts_manifest.py;
# ta/te/mr reuse them as placeholders until indic-speak's native voices for those languages
# are verified (or until the TTS runners map a model-agnostic "default" speaker at runtime).
DEFAULT_SPEAKERS = {
    "en": "Kavya",
    "hi": "Amit",
    "kn": "Deepika",
    "ta": "Kavya",
    "te": "Deepika",
    "mr": "Amit",
}

FLEURS_LANG_MAP = {
    "en": "en_us",
    "hi": "hi_in",
    "kn": "kn_in",
    "ta": "ta_in",
    "te": "te_in",
    "mr": "mr_in",
}

# Unicode code-point blocks (inclusive start, end) for each Indic target script:
# Devanagari (hi/mr), Kannada (kn), Tamil (ta), and Telugu (te).
# Used by wikisource() via has_script() to reject random Wikisource pages that contain
# no text in the target script (e.g., blank scans, English title pages, or markup-only pages).
INDIC_SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "mr": (0x0900, 0x097F),  # Devanagari
    "kn": (0x0C80, 0x0CFF),  # Kannada
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
}


# ------------------------------------------------------------------ core helpers

def log(msg: str):
    """Print a status line immediately (flushed for live progress logs)."""
    print(msg, flush=True)


def load_dataset_config(path: str | Path | None = None) -> dict:
    """Load the dataset manifest specification from config/datasets.yaml or a custom YAML path."""
    if path is None:
        return load_yaml("datasets.yaml")
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def hf_token_for(
    repo: str,
    cfg: dict | None = None,
    *,
    env: dict[str, str] | None = None,
) -> str | None:
    """Resolve the right HF token for `repo` without ever logging secrets.

    Private Bodhan datasets prefer BODHAN_HF_TOKEN and fall back to HF_TOKEN.
    Public gated datasets use HF_TOKEN (or None to let huggingface_hub use cached login).
    """
    env_map = os.environ if env is None else env
    tokens_cfg = (cfg or {}).get("tokens") or {}
    default_env = tokens_cfg.get("default_env", "HF_TOKEN")
    bodhan_env = tokens_cfg.get("bodhan_private_env", "BODHAN_HF_TOKEN")
    bodhan_repos = set(tokens_cfg.get("bodhan_private_repos") or BODHAN_PRIVATE_REPOS)

    default_tok = (env_map.get(default_env) or "").strip() or None
    if repo in bodhan_repos:
        bodhan_tok = (env_map.get(bodhan_env) or "").strip() or None
        return bodhan_tok or default_tok
    return default_tok


def size_bucket(value: float, edges: list[float], labels: list[str]) -> str:
    """Map a numeric size (duration, chars, or tokens) into its configured bucket label."""
    for edge, label in zip(edges, labels):
        if value < edge:
            return label
    return labels[-1]


def assign_splits(
    items: list[dict],
    *,
    measure: int = 500,
    confirm: int = 200,
    stratify_by: tuple[str, ...] = ("language",),
    seed: int = 42,
) -> list[dict]:
    """Deterministically assign `measure` / `confirm` splits stratified by `stratify_by`.

    Preserves the measure:confirm ratio within every stratum and adjusts remainder counts
    so the exact target split totals are reached whenever len(items) == measure + confirm.
    """
    if not items:
        return []
    total = len(items)
    target_confirm = round(total * confirm / (measure + confirm))
    if total == measure + confirm:
        target_confirm = confirm

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for item in items:
        key = tuple(item.get(k, "unknown") for k in stratify_by)
        groups[key].append(dict(item))

    rng = random.Random(seed)
    quotas: dict[tuple, int] = {}
    remainders: list[tuple[float, tuple]] = []
    assigned_confirm = 0
    for key in sorted(groups):
        grp = sorted(groups[key], key=lambda x: str(x.get("id", "")))
        rng.shuffle(grp)
        groups[key] = grp
        exact = len(grp) * target_confirm / total
        q = min(len(grp), int(exact))
        quotas[key] = q
        assigned_confirm += q
        remainders.append((exact - q, key))

    # Distribute leftover confirm slots to strata with largest fractional remainder.
    remainders.sort(key=lambda pair: (-pair[0], pair[1]))
    for _, key in remainders:
        if assigned_confirm >= target_confirm:
            break
        if quotas[key] < len(groups[key]):
            quotas[key] += 1
            assigned_confirm += 1

    out = []
    for key in sorted(groups):
        q = quotas[key]
        for idx, item in enumerate(groups[key]):
            item["split"] = "confirm" if idx < q else "measure"
            out.append(item)
    out.sort(key=lambda x: str(x.get("id", "")))
    return out


class DedupeTracker:
    """Prevents overlapping clips/texts across sources (e.g. asr-eval-500 vs Svarah/FLEURS)."""

    def __init__(self):
        self.source_ids: set[str] = set()
        self.sha256s: set[str] = set()
        self.norm_texts: set[tuple[str, str]] = set()

    def seen(
        self,
        *,
        source_id: str | None = None,
        sha256: str | None = None,
        lang: str | None = None,
        text: str | None = None,
    ) -> bool:
        """Return True if an item matches any previously seen source ID, file hash, or normalized text."""
        if source_id and source_id in self.source_ids:
            return True
        if sha256 and sha256 in self.sha256s:
            return True
        if lang and text:
            key = (lang, normalize_asr_text(text, lang=lang))
            if key[1] and key in self.norm_texts:
                return True
        return False

    def add(
        self,
        *,
        source_id: str | None = None,
        sha256: str | None = None,
        lang: str | None = None,
        text: str | None = None,
    ):
        """Record an item's source ID, file SHA-256, and normalized text for cross-source deduplication."""
        if source_id:
            self.source_ids.add(source_id)
        if sha256:
            self.sha256s.add(sha256)
        if lang and text:
            norm = normalize_asr_text(text, lang=lang)
            if norm:
                self.norm_texts.add((lang, norm))


def http_get(url: str, timeout=60, tries=3) -> bytes:
    """Fetch raw bytes from a URL with simple linear backoff retries."""
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"GET failed after {tries} tries: {url} ({last})")


def hf_file(
    repo: str,
    filename: str,
    cache: Path,
    *,
    revision: str | None = None,
    cfg: dict | None = None,
) -> Path:
    """Download a single file from a Hugging Face dataset repo into `cache` using the routed token."""
    from huggingface_hub import hf_hub_download

    token = hf_token_for(repo, cfg)
    return Path(
        hf_hub_download(
            repo,
            filename,
            repo_type="dataset",
            revision=revision,
            cache_dir=str(cache),
            token=token,
        )
    )


def hf_list_files(repo: str, *, cfg: dict | None = None) -> list[str]:
    """List all repository file paths in a Hugging Face dataset using the routed token."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token_for(repo, cfg))
    return list(api.list_repo_files(repo, repo_type="dataset"))


def bytes_sha256(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def to_wav16k(data: bytes | Path, dst: Path) -> float:
    """Decode any soundfile-readable audio, write 16 kHz mono PCM16 WAV, return seconds."""
    import numpy as np
    import soundfile as sf

    src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else str(data)
    wav, sr = sf.read(src, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        idx = np.linspace(0, len(wav) - 1, int(len(wav) * 16000 / sr))
        wav = np.interp(idx, np.arange(len(wav)), wav).astype("float32")
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), wav, 16000, subtype="PCM_16")
    return len(wav) / 16000


def clean(t: str) -> str:
    """Apply Unicode NFC normalization and collapse runs of whitespace."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip()


def approx_tokens(text: str) -> int:
    """Estimate token count from whitespace-split word count (~1.33 tokens/word) for bucketing."""
    return max(1, int(len((text or "").split()) * 1.33))


def has_script(text: str, lo: int, hi: int) -> bool:
    """Return True if `text` contains at least one character in the Unicode range [lo, hi]."""
    return any(lo <= ord(c) <= hi for c in text)


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    """Read a CSV/TSV file with automatic delimiter sniffing, returning (columns, rows)."""
    raw = path.read_bytes().decode("utf-8-sig", "replace")
    try:
        dialect = csv.Sniffer().sniff(raw[:5000], delimiters=",\t;")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.DictReader(io.StringIO(raw), dialect=dialect))
    return (list(rows[0].keys()) if rows else []), rows


def guess_url_col(cols, rows, exts):
    """Identify the CSV column whose values look like URLs or file paths matching `exts`."""
    best, score = None, 0
    for c in cols:
        vals = [str(r.get(c) or "") for r in rows[:200]]
        n = sum(1 for v in vals if v.startswith("http") or v.lower().endswith(exts))
        if n > score:
            best, score = c, n
    return best if score else None


def guess_text_col(cols, rows, lo=0x0900, hi=0x097F, exclude=()):
    """Identify the CSV column containing the most characters in the target Unicode script range."""
    best, score = None, 0
    for c in cols:
        if c in exclude:
            continue
        n = sum(len(re.findall(f"[{chr(lo)}-{chr(hi)}]", str(r.get(c) or ""))) for r in rows[:200])
        if n > score:
            best, score = c, n
    return best


# ------------------------------------------------------------------ ASR builders

def bodhan_asr_eval(
    a,
    out_audio: Path,
    out_long: Path,
    cache: Path,
    asr_items: list[dict],
    long_items: list[dict],
    dedupe: DedupeTracker,
    cfg: dict,
):
    """Ingest bodhan-ai/asr-eval-500: <= 30 s clips into core ASR, > 30 s into asr_long.

    Source: https://huggingface.co/datasets/bodhan-ai/asr-eval-500
    """
    repo = "bodhan-ai/asr-eval-500"
    mpath = hf_file(repo, "manifest.jsonl", cache, cfg=cfg)
    rows = [json.loads(l) for l in mpath.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts_cfg = cfg["modalities"]["asr"]["sources"]["bodhan_asr_eval_500"]["counts"]
    max_s = float(cfg["modalities"]["asr"].get("max_audio_s", 30.0))

    by_lang_short: dict[str, list[dict]] = defaultdict(list)
    long_rows = []
    for r in rows:
        dur = float(r.get("duration") or 0.0)
        if dur > max_s:
            long_rows.append(r)
        elif r.get("lang") in counts_cfg and dur >= 1.0:
            by_lang_short[r["lang"]].append(r)

    rng = random.Random(int(cfg.get("seed", 42)))
    kept_core = 0
    for lang, quota in counts_cfg.items():
        pool = sorted(by_lang_short.get(lang, []), key=lambda x: x["id"])
        rng.shuffle(pool)
        got = 0
        for r in pool:
            if got >= quota:
                break
            wav_src = hf_file(repo, r["audio"], cache, cfg=cfg)
            raw = wav_src.read_bytes()
            sha = bytes_sha256(raw)
            text = clean(r.get("text") or "")
            if not text or dedupe.seen(source_id=r.get("source_id"), sha256=sha, lang=lang, text=text):
                continue
            dst = out_audio / f"bodhan_asr_{lang}_{got:03d}.wav"
            secs = to_wav16k(raw, dst)
            if secs < 1.0 or secs > max_s:
                dst.unlink(missing_ok=True)
                continue
            dedupe.add(source_id=r.get("source_id"), sha256=sha, lang=lang, text=text)
            asr_items.append(
                {
                    "id": f"asr_bodhan_{lang}_{got:03d}",
                    "modality": "asr",
                    "language": lang,
                    "source": f"bodhan_asr_eval_500:{r.get('source', 'unknown')}",
                    "source_id": r.get("source_id"),
                    "licence": r.get("licence", "Mixed CC BY 4.0 / MS Research Open Data"),
                    "input": f"audio/{dst.name}",
                    "reference": text,
                    "duration_s": round(secs, 3),
                    "bucket": size_bucket(secs, [5.0, 15.0], ["<5s", "5-15s", "15-30s"]),
                    "noise_label": r.get("noise_label"),
                    "codemixed": bool(r.get("codemixed")),
                    "sha256": sha,
                }
            )
            got += 1
            kept_core += 1
        log(f"  bodhan_asr_eval_500 {lang} (<=30s): kept {got}/{quota}")

    # Park all > 30 s clips in asr_long/ side track
    out_long_audio = out_long / "audio"
    out_long_audio.mkdir(parents=True, exist_ok=True)
    for idx, r in enumerate(sorted(long_rows, key=lambda x: x["id"])):
        wav_src = hf_file(repo, r["audio"], cache, cfg=cfg)
        dst = out_long_audio / Path(r["audio"]).name
        if not dst.exists():
            dst.write_bytes(wav_src.read_bytes())
        long_items.append(
            {
                "id": f"asr_long_{idx:03d}_{r['id']}",
                "modality": "asr_long",
                "language": r.get("lang"),
                "source": f"bodhan_asr_eval_500:{r.get('source', 'unknown')}",
                "source_id": r.get("source_id"),
                "licence": r.get("licence", "Mixed CC BY 4.0 / MS Research Open Data"),
                "input": f"audio/{dst.name}",
                "reference": clean(r.get("text") or ""),
                "duration_s": round(float(r.get("duration") or 0.0), 3),
                "noise_label": r.get("noise_label"),
                "codemixed": bool(r.get("codemixed")),
            }
        )
    log(f"  bodhan_asr_eval_500: kept {kept_core} core <=30s clips, parked {len(long_items)} >30s clips in asr_long/")


def readnet(a, out_audio: Path, cache: Path, asr_items: list[dict], dedupe: DedupeTracker, cfg: dict):
    """Pratham ReadNet: children reading aloud in Hindi + Marathi.

    Source: https://huggingface.co/datasets/PrathamOrgAI/ReadNet
    """
    counts_cfg = cfg["modalities"]["asr"]["sources"]["readnet"]["counts"]
    files = {"hi": "HI_Paras_Stories.csv", "mr": "MR_Paras_Stories.csv"}
    for lang, fname in files.items():
        quota = a.readnet_per_lang if a.readnet_per_lang is not None else counts_cfg.get(lang, 0)
        if quota <= 0:
            continue
        path = hf_file("PrathamOrgAI/ReadNet", fname, cache, cfg=cfg)
        cols, rows = read_csv(path)
        acol = a.readnet_audio_col or guess_url_col(cols, rows, (".wav", ".mp3", ".flac", ".m4a", ".ogg"))
        tcol = a.readnet_text_col or guess_text_col(cols, rows, exclude=(acol,))
        if not acol or not tcol:
            raise RuntimeError(f"{fname}: could not identify audio/text columns from {cols}")
        rng = random.Random(int(cfg.get("seed", 42)) + 1)
        rng.shuffle(rows)
        got = 0
        for r in rows:
            if got >= quota:
                break
            url, text = str(r.get(acol) or "").strip(), clean(str(r.get(tcol) or ""))
            if not url or not text or dedupe.seen(lang=lang, text=text):
                continue
            try:
                data = (
                    http_get(url)
                    if url.startswith("http")
                    else hf_file("PrathamOrgAI/ReadNet", url.lstrip("/"), cache, cfg=cfg).read_bytes()
                )
            except Exception as e:  # noqa: BLE001
                log(f"    skip (download failed): {e}")
                continue
            dst = out_audio / f"readnet_{lang}_{got:03d}.wav"
            try:
                secs = to_wav16k(data, dst)
            except Exception as e:  # noqa: BLE001
                log(f"    skip (decode failed): {e}")
                continue
            if secs < 1.0 or secs > 30.0:
                dst.unlink(missing_ok=True)
                continue
            sha = bytes_sha256(dst.read_bytes())
            dedupe.add(sha256=sha, lang=lang, text=text)
            asr_items.append(
                {
                    "id": f"asr_readnet_{lang}_{got:03d}",
                    "modality": "asr",
                    "language": lang,
                    "source": "readnet",
                    "licence": "CC BY-NC 4.0",
                    "input": f"audio/{dst.name}",
                    "reference": text,
                    "duration_s": round(secs, 3),
                    "bucket": size_bucket(secs, [5.0, 15.0], ["<5s", "5-15s", "15-30s"]),
                    "sha256": sha,
                }
            )
            got += 1
        log(f"  ReadNet {lang}: kept {got}/{quota} clips")


def fleurs_asr(
    a,
    out_audio: Path,
    cache: Path,
    asr_items: list[dict],
    dedupe: DedupeTracker,
    fleurs_used_texts: dict[str, set[str]],
    cfg: dict,
):
    """Google FLEURS test split across en, hi, kn, ta, te, mr (deduped against asr-eval-500).

    Source: https://huggingface.co/datasets/google/fleurs
    """
    counts_cfg = cfg["modalities"]["asr"]["sources"]["fleurs"]["counts"]
    for lang, code in FLEURS_LANG_MAP.items():
        quota = a.fleurs_per_lang if a.fleurs_per_lang is not None else counts_cfg.get(lang, 0)
        if quota <= 0:
            continue
        tsv = hf_file("google/fleurs", f"data/{code}/test.tsv", cache, cfg=cfg)
        refs = {}
        for line in tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                refs[parts[1]] = clean(parts[2])
        tar_path = hf_file("google/fleurs", f"data/{code}/audio/test.tar.gz", cache, cfg=cfg)
        candidates = [fn for fn, txt in sorted(refs.items()) if not dedupe.seen(lang=lang, text=txt)]
        random.Random(int(cfg.get("seed", 42)) + 2).shuffle(candidates)
        wanted = set(candidates[: int(quota * 1.5) + 10])
        got = 0
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf:
                if got >= quota:
                    break
                name = Path(m.name).name
                if not m.isfile() or name not in wanted:
                    continue
                text = refs[name]
                if dedupe.seen(lang=lang, text=text):
                    continue
                dst = out_audio / f"fleurs_{lang}_{got:03d}.wav"
                secs = to_wav16k(tf.extractfile(m).read(), dst)
                if secs < 1.0 or secs > 30.0:
                    dst.unlink(missing_ok=True)
                    continue
                sha = bytes_sha256(dst.read_bytes())
                dedupe.add(source_id=f"FLEURS|{code}|{name}", sha256=sha, lang=lang, text=text)
                fleurs_used_texts[lang].add(text)
                asr_items.append(
                    {
                        "id": f"asr_fleurs_{lang}_{got:03d}",
                        "modality": "asr",
                        "language": lang,
                        "source": "fleurs",
                        "source_id": f"FLEURS|{code}|{name}",
                        "licence": "CC BY 4.0",
                        "input": f"audio/{dst.name}",
                        "reference": text,
                        "duration_s": round(secs, 3),
                        "bucket": size_bucket(secs, [5.0, 15.0], ["<5s", "5-15s", "15-30s"]),
                        "sha256": sha,
                    }
                )
                got += 1
        log(f"  FLEURS {code}: kept {got}/{quota} clips")


def svarah_asr(out_audio: Path, cache: Path, asr_items: list[dict], dedupe: DedupeTracker, cfg: dict):
    """ai4bharat/Svarah test split (gated; uses HF_TOKEN), deduplicated against asr-eval-500.

    Source: https://huggingface.co/datasets/ai4bharat/Svarah
    """
    import pyarrow.parquet as pq

    repo = "ai4bharat/Svarah"
    quota = cfg["modalities"]["asr"]["sources"]["svarah"]["counts"].get("en", 0)
    if quota <= 0:
        return
    shards = sorted(f for f in hf_list_files(repo, cfg=cfg) if f.endswith(".parquet"))
    got = 0
    for shard in shards:
        if got >= quota:
            break
        p = hf_file(repo, shard, cache, cfg=cfg)
        for batch in pq.ParquetFile(p).iter_batches(batch_size=16):
            for r in batch.to_pylist():
                if got >= quota:
                    break
                text = clean(str(r.get("text") or r.get("sentence") or ""))
                audio = r.get("audio") or {}
                raw = audio.get("bytes") if isinstance(audio, dict) else None
                if not text or not raw or dedupe.seen(lang="en", text=text):
                    continue
                dst = out_audio / f"svarah_en_{got:03d}.wav"
                secs = to_wav16k(raw, dst)
                if secs < 1.0 or secs > 30.0:
                    dst.unlink(missing_ok=True)
                    continue
                sha = bytes_sha256(dst.read_bytes())
                if dedupe.seen(sha256=sha):
                    dst.unlink(missing_ok=True)
                    continue
                dedupe.add(sha256=sha, lang="en", text=text)
                asr_items.append(
                    {
                        "id": f"asr_svarah_en_{got:03d}",
                        "modality": "asr",
                        "language": "en",
                        "source": "svarah",
                        "licence": "CC BY 4.0 (gated)",
                        "input": f"audio/{dst.name}",
                        "reference": text,
                        "duration_s": round(secs, 3),
                        "bucket": size_bucket(secs, [5.0, 15.0], ["<5s", "5-15s", "15-30s"]),
                        "sha256": sha,
                    }
                )
                got += 1
    log(f"  Svarah en: kept {got}/{quota} clips")


def indicvoices_asr(out_audio: Path, cache: Path, asr_items: list[dict], dedupe: DedupeTracker, cfg: dict):
    """ai4bharat/IndicVoices valid split (gated; downloads only 1-2 parquet shards per language).

    Source: https://huggingface.co/datasets/ai4bharat/IndicVoices
    """
    import pyarrow.parquet as pq

    repo = "ai4bharat/IndicVoices"
    counts_cfg = cfg["modalities"]["asr"]["sources"]["indicvoices"]["counts"]
    lang_folder = {"hi": "hindi", "kn": "kannada", "ta": "tamil", "te": "telugu", "mr": "marathi"}
    all_files = hf_list_files(repo, cfg=cfg)
    for lang, quota in counts_cfg.items():
        if quota <= 0:
            continue
        folder = lang_folder[lang]
        shards = sorted(
            f for f in all_files if f.endswith(".parquet") and folder in f.lower() and "valid" in f.lower()
        )[:2]
        got = 0
        for shard in shards:
            if got >= quota:
                break
            p = hf_file(repo, shard, cache, cfg=cfg)
            for batch in pq.ParquetFile(p).iter_batches(batch_size=16):
                for r in batch.to_pylist():
                    if got >= quota:
                        break
                    text = clean(str(r.get("text") or r.get("normalized") or ""))
                    audio = r.get("audio") or {}
                    raw = audio.get("bytes") if isinstance(audio, dict) else None
                    if not text or not raw or dedupe.seen(lang=lang, text=text):
                        continue
                    dst = out_audio / f"indicvoices_{lang}_{got:03d}.wav"
                    secs = to_wav16k(raw, dst)
                    if secs < 1.0 or secs > 30.0:
                        dst.unlink(missing_ok=True)
                        continue
                    sha = bytes_sha256(dst.read_bytes())
                    dedupe.add(sha256=sha, lang=lang, text=text)
                    asr_items.append(
                        {
                            "id": f"asr_indicvoices_{lang}_{got:03d}",
                            "modality": "asr",
                            "language": lang,
                            "source": "indicvoices",
                            "licence": "CC BY 4.0 (gated)",
                            "input": f"audio/{dst.name}",
                            "reference": text,
                            "duration_s": round(secs, 3),
                            "bucket": size_bucket(secs, [5.0, 15.0], ["<5s", "5-15s", "15-30s"]),
                            "sha256": sha,
                        }
                    )
                    got += 1
        log(f"  IndicVoices {lang}: kept {got}/{quota} clips")


# ------------------------------------------------------------------ OCR builders

def bodhan_indic_ocr(
    out_pages: Path,
    refs_dir: Path,
    layouts_dir: Path,
    cache: Path,
    ocr_items: list[dict],
    cfg: dict,
):
    """Ingest bodhan-ai/indic-ocr-sample-data (indicpages/ + iiith_hw/; skips indicpages_pdfs/).

    Source: https://huggingface.co/datasets/bodhan-ai/indic-ocr-sample-data
    """
    repo = "bodhan-ai/indic-ocr-sample-data"
    rng = random.Random(int(cfg.get("seed", 42)) + 10)

    # 1) indicpages (modern printed pages + layout JSON)
    ip_counts = cfg["modalities"]["ocr"]["sources"]["bodhan_indicpages"]["counts"]
    manifest_p = hf_file(repo, "indicpages/manifest.csv", cache, cfg=cfg)
    _, ip_rows = read_csv(manifest_p)
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in ip_rows:
        by_lang[r.get("lang_code", "")].append(r)

    for lang, quota in ip_counts.items():
        pool = sorted(by_lang.get(lang, []), key=lambda x: x.get("image", ""))
        rng.shuffle(pool)
        got = 0
        for r in pool:
            if got >= quota:
                break
            img_src = hf_file(repo, f"indicpages/{r['image']}", cache, cfg=cfg)
            txt_src = hf_file(repo, f"indicpages/{r['text']}", cache, cfg=cfg)
            js_src = hf_file(repo, f"indicpages/{r['json']}", cache, cfg=cfg)
            stem = f"indicpages_{lang}_{got:03d}"
            dst_img = out_pages / f"{stem}{img_src.suffix.lower() or '.png'}"
            dst_ref = refs_dir / f"{stem}.txt"
            dst_lay = layouts_dir / f"{stem}.json"
            dst_img.write_bytes(img_src.read_bytes())
            ref_txt = txt_src.read_text(encoding="utf-8", errors="replace")
            dst_ref.write_text(ref_txt, encoding="utf-8")
            dst_lay.write_bytes(js_src.read_bytes())
            ocr_items.append(
                {
                    "id": f"ocr_{stem}",
                    "modality": "ocr",
                    "language": lang,
                    "source": "bodhan_indicpages",
                    "domain": r.get("domain"),
                    "appearance": r.get("appearance"),
                    "licence": "Bodhan internal benchmark",
                    "input": f"pages/{dst_img.name}",
                    "reference": f"pages/refs/{dst_ref.name}",
                    "layout_path": f"pages/layouts/{dst_lay.name}",
                    "reference_chars": len(ref_txt),
                    "bucket": size_bucket(len(ref_txt), [500, 2000], ["<500", "500-2000", ">2000"]),
                }
            )
            got += 1
        log(f"  bodhan_indicpages {lang}: kept {got}/{quota} pages")

    # 2) iiith_hw (handwritten page photos across en + all 5 Indic languages)
    hw_counts = cfg["modalities"]["ocr"]["sources"]["bodhan_iiith_hw"]["counts"]
    all_files = hf_list_files(repo, cfg=cfg)
    for lang, quota in hw_counts.items():
        imgs = sorted(f for f in all_files if f.startswith(f"iiith_hw/{lang}/images/"))
        rng.shuffle(imgs)
        got = 0
        for img_rel in imgs:
            if got >= quota:
                break
            base_stem = Path(img_rel).stem
            txt_rel = f"iiith_hw/{lang}/text/{base_stem}.txt"
            if txt_rel not in all_files:
                continue
            img_src = hf_file(repo, img_rel, cache, cfg=cfg)
            txt_src = hf_file(repo, txt_rel, cache, cfg=cfg)
            stem = f"iiith_hw_{lang}_{got:03d}"
            dst_img = out_pages / f"{stem}{img_src.suffix.lower() or '.jpg'}"
            dst_ref = refs_dir / f"{stem}.txt"
            dst_img.write_bytes(img_src.read_bytes())
            ref_txt = txt_src.read_text(encoding="utf-8", errors="replace")
            dst_ref.write_text(ref_txt, encoding="utf-8")
            ocr_items.append(
                {
                    "id": f"ocr_{stem}",
                    "modality": "ocr",
                    "language": lang,
                    "source": "bodhan_iiith_hw",
                    "licence": "Public handwritten test set (IIIT-H; source prompt GT)",
                    "input": f"pages/{dst_img.name}",
                    "reference": f"pages/refs/{dst_ref.name}",
                    "reference_chars": len(ref_txt),
                    "bucket": size_bucket(len(ref_txt), [500, 2000], ["<500", "500-2000", ">2000"]),
                }
            )
            got += 1
        log(f"  bodhan_iiith_hw {lang}: kept {got}/{quota} pages")


def omnidocbench(
    a,
    out_pages: Path,
    refs_dir: Path,
    layouts_dir: Path,
    cache: Path,
    ocr_items: list[dict],
    cfg: dict,
):
    """Download English textbook/exam/book/note pages from OmniDocBench with reading-order text and layout JSON.

    Source: https://huggingface.co/datasets/opendatalab/OmniDocBench
    """
    meta = json.loads(hf_file("opendatalab/OmniDocBench", "OmniDocBench.json", cache, cfg=cfg).read_text(encoding="utf-8"))
    want = tuple(cfg["modalities"]["ocr"]["sources"]["omnidocbench"].get("data_sources", ("book", "colorful_textbook", "exam_paper", "note")))
    quota = a.omnidoc_n if a.omnidoc_n is not None else cfg["modalities"]["ocr"]["sources"]["omnidocbench"]["counts"]["en"]
    picks = []
    for p in meta:
        info = p.get("page_info", p)
        attr = info.get("page_attribute", {}) if isinstance(info, dict) else {}
        src = str(attr.get("data_source", "")).lower()
        langv = str(attr.get("language", "")).lower()
        img = info.get("image_path") if isinstance(info, dict) else None
        if img and any(w in src for w in want) and ("english" in langv or not langv):
            picks.append((src, img, p))
    random.Random(int(cfg.get("seed", 42)) + 4).shuffle(picks)
    got = 0
    for src, img, page_obj in picks:
        if got >= quota:
            break
        try:
            path = hf_file("opendatalab/OmniDocBench", f"images/{img}", cache, cfg=cfg)
        except Exception as e:  # noqa: BLE001
            log(f"    skip {img}: {e}")
            continue
        stem = f"omnidoc_{re.sub(r'[^a-z]+', '', src)}_{got:03d}"
        dst_img = out_pages / f"{stem}{Path(img).suffix}"
        dst_ref = refs_dir / f"{stem}.txt"
        dst_lay = layouts_dir / f"{stem}.json"
        dst_img.write_bytes(path.read_bytes())
        blocks = sorted(
            (b for b in (page_obj.get("layout_dets") or []) if not b.get("ignore") and (b.get("text") or "").strip()),
            key=lambda b: (b.get("order") if b.get("order") is not None else 10**9),
        )
        ref_txt = "\n\n".join(clean(b["text"]) for b in blocks)
        dst_ref.write_text(ref_txt, encoding="utf-8")
        dst_lay.write_text(json.dumps(page_obj, ensure_ascii=False), encoding="utf-8")
        ocr_items.append(
            {
                "id": f"ocr_{stem}",
                "modality": "ocr",
                "language": "en",
                "source": "omnidocbench",
                "domain": src,
                "licence": "Research use only",
                "input": f"pages/{dst_img.name}",
                "reference": f"pages/refs/{dst_ref.name}",
                "layout_path": f"pages/layouts/{dst_lay.name}",
                "reference_chars": len(ref_txt),
                "bucket": size_bucket(len(ref_txt), [500, 2000], ["<500", "500-2000", ">2000"]),
            }
        )
        got += 1
    log(f"  OmniDocBench en: kept {got}/{quota} pages")


def drawedumath(a, out_pages: Path, cache: Path, ocr_items: list[dict], cfg: dict):
    """Download English handwritten math answer images from DrawEduMath (flagged for adult dual-transcription).

    Source: https://huggingface.co/datasets/Heffernan-WPI-Lab/DrawEduMath
    """
    quota = a.drawedumath_n if a.drawedumath_n is not None else cfg["modalities"]["ocr"]["sources"]["drawedumath"]["counts"]["en"]
    path = hf_file("Heffernan-WPI-Lab/DrawEduMath", "Data/DrawEduMath_QA.csv", cache, cfg=cfg)
    cols, rows = read_csv(path)
    ucol = a.drawedumath_image_col or guess_url_col(cols, rows, (".png", ".jpg", ".jpeg", ".webp"))
    if not ucol:
        raise RuntimeError(f"DrawEduMath: no image-link column found in {cols}")
    urls = []
    for r in rows:
        u = str(r.get(ucol) or "").strip()
        if u.startswith("http") and u not in urls:
            urls.append(u)
    random.Random(int(cfg.get("seed", 42)) + 3).shuffle(urls)
    got = 0
    for u in urls:
        if got >= quota:
            break
        ext = Path(urllib.parse.urlparse(u).path).suffix.lower() or ".png"
        stem = f"drawedumath_{got:03d}"
        dst = out_pages / f"{stem}{ext}"
        if not dst.exists():
            try:
                dst.write_bytes(http_get(u))
            except Exception as e:  # noqa: BLE001
                log(f"    skip: {e}")
                continue
        ocr_items.append(
            {
                "id": f"ocr_{stem}",
                "modality": "ocr",
                "language": "en",
                "source": "drawedumath",
                "licence": "CC BY-NC 4.0",
                "input": f"pages/{dst.name}",
                "reference": f"pages/refs/{stem}.txt",
                "needs_human_transcription": True,
                "bucket": "pending_transcription",
            }
        )
        got += 1
    log(f"  DrawEduMath en: kept {got}/{quota} images")


def wikisource(a, out_pages: Path, refs_dir: Path, ocr_items: list[dict], cfg: dict):
    """Proofread Wikisource pages (quality >= 3) across hi, kn, ta, te, mr.

    Source: https://<lang>.wikisource.org/w/api.php (MediaWiki ProofreadPage API)
    """
    counts_cfg = cfg["modalities"]["ocr"]["sources"]["wikisource"]["counts"]
    for lang, (lo, hi) in INDIC_SCRIPT_RANGES.items():
        quota = a.wikisource_per_lang if a.wikisource_per_lang is not None else counts_cfg.get(lang, 0)
        if quota <= 0:
            continue
        api = f"https://{lang}.wikisource.org/w/api.php"
        info = json.loads(http_get(f"{api}?action=query&meta=proofreadinfo&format=json"))
        ns = info["query"]["proofreadnamespaces"]["page"]["id"]
        got, tries = 0, 0
        while got < quota and tries < 20:
            tries += 1
            q = (
                f"{api}?action=query&format=json&generator=random&grnnamespace={ns}&grnlimit=20"
                f"&prop=proofread|imageforpage|revisions&rvprop=content&rvslots=main"
                f"&prppifpprop=filename|fullsize|responsiveimages&prppifpsize=1600"
            )
            pages = json.loads(http_get(q)).get("query", {}).get("pages", {})
            for p in pages.values():
                if got >= quota:
                    break
                quality = (p.get("proofread") or {}).get("quality", 0)
                ifp = p.get("imageforpage") or {}
                url = (
                    (ifp.get("responsiveimages") or {}).get("2")
                    or (ifp.get("responsiveimages") or {}).get("1.5")
                    or ifp.get("fullsize")
                )
                revs = p.get("revisions") or []
                text = (revs[0].get("slots", {}).get("main", {}) or {}).get("*", "") if revs else ""
                if quality < 3 or not url or not has_script(text, lo, hi):
                    continue
                if url.startswith("//"):
                    url = "https:" + url
                ext = Path(urllib.parse.urlparse(url).path).suffix.lower() or ".jpg"
                stem = f"wikisource_{lang}_{got:03d}"
                dst = out_pages / f"{stem}{ext}"
                try:
                    dst.write_bytes(http_get(url))
                except Exception as e:  # noqa: BLE001
                    log(f"    skip: {e}")
                    continue
                body = re.sub(r"<noinclude>.*?</noinclude>", "", text, flags=re.S)
                body = re.sub(r"\[\[[^\]]*\|([^\]]+)\]\]", r"\1", body)
                body = re.sub(r"\{\{[^}]+\}\}", "", body).strip()
                dst_ref = refs_dir / f"{stem}.txt"
                dst_ref.write_text(body, encoding="utf-8")
                ocr_items.append(
                    {
                        "id": f"ocr_{stem}",
                        "modality": "ocr",
                        "language": lang,
                        "source": "wikisource",
                        "licence": "Scans mostly public domain; text CC BY-SA",
                        "input": f"pages/{dst.name}",
                        "reference": f"pages/refs/{dst_ref.name}",
                        "reference_chars": len(body),
                        "bucket": size_bucket(len(body), [500, 2000], ["<500", "500-2000", ">2000"]),
                    }
                )
                got += 1
            time.sleep(1)
        log(f"  Wikisource {lang}: kept {got}/{quota} pages")


# ------------------------------------------------------------------ TTS builder

def build_tts(
    out_tts: Path,
    cache: Path,
    fleurs_used_texts: dict[str, set[str]],
    cfg: dict,
    *,
    hard_cases_path: Path | None = None,
    translated_mathdial_path: Path | None = None,
) -> list[dict]:
    """Build tts/manifest.jsonl + tts/texts.tsv (MathDial train + FLEURS disjoint + Sarvam TTS + local sets).

    Sources:
      - MathDial (train split): https://huggingface.co/datasets/eth-nlped/mathdial
      - Google FLEURS (test split): https://huggingface.co/datasets/google/fleurs
      - Sarvam TTS general benchmark: https://huggingface.co/datasets/sarvamai/tts-general-benchmark
    """
    import pyarrow.parquet as pq

    tts_cfg = cfg["modalities"]["tts"]
    speakers = tts_cfg.get("default_speakers") or DEFAULT_SPEAKERS
    rng = random.Random(int(cfg.get("seed", 42)) + 20)
    items: list[dict] = []

    # 1) MathDial train teacher utterances (en)
    md_quota = tts_cfg["sources"]["mathdial_en"]["counts"].get("en", 0)
    if md_quota > 0:
        md_file = hf_file("eth-nlped/mathdial", "train.jsonl", cache, cfg=cfg)
        lines = []
        for raw in md_file.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            obj = json.loads(raw)
            conv = str(obj.get("conversation") or "")
            for turn in conv.split("|EOM|"):
                t = turn.strip()
                if t.lower().startswith("teacher:"):
                    utt = clean(t.split(":", 1)[1])
                    if 20 <= len(utt) <= 600:
                        lines.append(utt)
        lines = sorted(set(lines))
        rng.shuffle(lines)
        for idx, text in enumerate(lines[:md_quota]):
            items.append(
                {
                    "id": f"tts_mathdial_en_{idx:03d}",
                    "modality": "tts",
                    "language": "en",
                    "speaker": speakers["en"],
                    "source": "mathdial_train",
                    "licence": "CC BY 4.0",
                    "input": text,
                    "reference": text,
                    "bucket": size_bucket(len(text), [80, 250], ["<80", "80-250", "250-600"]),
                }
            )
        log(f"  TTS MathDial en: kept {min(md_quota, len(lines))}/{md_quota}")

    # 2) FLEURS test sentences strictly disjoint from ASR
    fl_counts = tts_cfg["sources"]["fleurs_non_asr"]["counts"]
    for lang, quota in fl_counts.items():
        if quota <= 0:
            continue
        code = FLEURS_LANG_MAP[lang]
        tsv = hf_file("google/fleurs", f"data/{code}/test.tsv", cache, cfg=cfg)
        used = fleurs_used_texts.get(lang, set())
        pool = []
        for line in tsv.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                txt = clean(parts[2])
                if txt and txt not in used and 15 <= len(txt) <= 600:
                    pool.append(txt)
        pool = sorted(set(pool))
        rng.shuffle(pool)
        for idx, text in enumerate(pool[:quota]):
            items.append(
                {
                    "id": f"tts_fleurs_{lang}_{idx:03d}",
                    "modality": "tts",
                    "language": lang,
                    "speaker": speakers[lang],
                    "source": "fleurs_non_asr",
                    "licence": "CC BY 4.0",
                    "input": text,
                    "reference": text,
                    "bucket": size_bucket(len(text), [80, 250], ["<80", "80-250", "250-600"]),
                }
            )
        log(f"  TTS FLEURS {lang}: kept {min(quota, len(pool))}/{quota}")

    # 3) Sarvam TTS general benchmark (Indic)
    sv_cfg = tts_cfg["sources"]["sarvam_tts"]
    sv_path = hf_file(
        sv_cfg["repo"],
        "data/train-00000-of-00001.parquet",
        cache,
        revision=sv_cfg.get("revision"),
        cfg=cfg,
    )
    sv_rows = pq.read_table(sv_path).to_pylist()
    for lang, quota in sv_cfg["counts"].items():
        pool = [
            clean(r["text"])
            for r in sv_rows
            if r.get("language") == lang and r.get("eval_category") == "high_quality" and clean(r.get("text", ""))
        ]
        pool = sorted(set(pool))
        rng.shuffle(pool)
        for idx, text in enumerate(pool[:quota]):
            items.append(
                {
                    "id": f"tts_sarvam_{lang}_{idx:03d}",
                    "modality": "tts",
                    "language": lang,
                    "speaker": speakers[lang],
                    "source": "sarvam_tts",
                    "licence": "Sarvam dataset terms (internal eval)",
                    "input": text,
                    "reference": text,
                    "bucket": size_bucket(len(text), [80, 250], ["<80", "80-250", "250-600"]),
                }
            )
        log(f"  TTS Sarvam {lang}: kept {min(quota, len(pool))}/{quota}")

    # 4) Optional local hard cases (TSV/JSONL with lang, text, spoken) & translated MathDial
    for label, path in (("hard_cases", hard_cases_path), ("mathdial_indic_translated", translated_mathdial_path)):
        if path and path.is_file():
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                obj = json.loads(line) if path.suffix == ".jsonl" else None
                if obj is None:
                    parts = line.split("\t")
                    obj = {"language": parts[0], "text": parts[1], "spoken": parts[2] if len(parts) > 2 else None}
                lang = obj["language"]
                text = clean(obj["text"])
                rec = {
                    "id": f"tts_{label}_{lang}_{idx:03d}",
                    "modality": "tts",
                    "language": lang,
                    "speaker": speakers.get(lang, "Kavya"),
                    "source": label,
                    "licence": "Ours",
                    "input": text,
                    "reference": text,
                    "bucket": size_bucket(len(text), [80, 250], ["<80", "80-250", "250-600"]),
                }
                if obj.get("spoken"):
                    rec["spoken"] = clean(obj["spoken"])
                items.append(rec)

    items = assign_splits(items, measure=cfg["splits"]["measure"], confirm=cfg["splits"]["confirm"], seed=int(cfg.get("seed", 42)))
    out_tts.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_tts / "manifest.jsonl", items)
    with (out_tts / "texts.tsv").open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(f"{it['language']}\t{it['speaker']}\t{it['input']}\n")
    return items


# ------------------------------------------------------------------ Chatbot (llm_short) builder

def build_llm_short(out_dir: Path, cache: Path, cfg: dict, *, sharegpt_path: Path | None = None) -> list[dict]:
    """Build llm_short/manifest.jsonl + prompts_sharegpt.json (ShareGPT + Aya test en/te + MILU test).

    Sources:
      - ShareGPT V3: https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered
      - Aya dataset (test split, en & te): https://huggingface.co/datasets/CohereLabs/aya_dataset
      - AI4Bharat MILU (test split, gated): https://huggingface.co/datasets/ai4bharat/MILU
    """
    import pyarrow.parquet as pq

    scfg = cfg["modalities"]["llm_short"]
    rng = random.Random(int(cfg.get("seed", 42)) + 30)
    items: list[dict] = []

    # 1) ShareGPT V3 (en)
    sg_quota = scfg["sources"]["sharegpt"]["counts"].get("en", 0)
    if sharegpt_path and sharegpt_path.is_file() and sg_quota > 0:
        data = json.loads(sharegpt_path.read_text(encoding="utf-8", errors="replace"))
        pool = []
        for conv in data:
            turns = conv.get("conversations") or []
            if turns and turns[0].get("from") in ("human", "user"):
                prompt = clean(str(turns[0].get("value") or ""))
                if prompt and approx_tokens(prompt) <= 1024:
                    pool.append(prompt)
        rng.shuffle(pool)
        for idx, prompt in enumerate(pool[:sg_quota]):
            toks = approx_tokens(prompt)
            items.append(
                {
                    "id": f"chat_sharegpt_en_{idx:03d}",
                    "modality": "llm_short",
                    "language": "en",
                    "source": "sharegpt",
                    "kind": "open",
                    "licence": "ShareGPT V3 (internal benchmarking only)",
                    "input": prompt,
                    "reference": None,
                    "needs_reference_generation": True,
                    "prompt_tokens_est": toks,
                    "bucket": size_bucket(toks, [128, 512], ["<128", "128-512", "512-1024"]),
                }
            )
        log(f"  Chatbot ShareGPT en: kept {min(sg_quota, len(pool))}/{sg_quota}")

    # 2) CohereLabs/aya_dataset (test split only -> en & te)
    aya_cfg = scfg["sources"]["aya_test"]
    aya_p = hf_file(aya_cfg["repo"], "data/test-00000-of-00001.parquet", cache, cfg=cfg)
    aya_rows = pq.read_table(aya_p).to_pylist()
    code_map = {"en": "eng", "te": "tel"}
    for lang, quota in aya_cfg["counts"].items():
        if lang not in code_map or quota <= 0:
            continue
        pool = []
        for r in aya_rows:
            if r.get("language_code") != code_map[lang]:
                continue
            prompt = clean(str(r.get("inputs") or ""))
            ans = clean(str(r.get("targets") or ""))
            if not prompt or len(ans.split()) < 20 or approx_tokens(prompt) > 1024:
                continue
            if re.search(r"\b(translat|paraphras)\w*\b", prompt, re.I):
                continue
            pool.append((prompt, ans))
        rng.shuffle(pool)
        for idx, (prompt, ans) in enumerate(pool[:quota]):
            toks = approx_tokens(prompt)
            items.append(
                {
                    "id": f"chat_aya_{lang}_{idx:03d}",
                    "modality": "llm_short",
                    "language": lang,
                    "source": "aya_test",
                    "kind": "open",
                    "licence": "Apache 2.0",
                    "input": prompt,
                    "reference": ans,
                    "prompt_tokens_est": toks,
                    "bucket": size_bucket(toks, [128, 512], ["<128", "128-512", "512-1024"]),
                }
            )
        log(f"  Chatbot Aya test {lang}: kept {min(quota, len(pool))}/{quota}")

    # 3) ai4bharat/MILU (test split; en 100, te 30, hi/kn/ta/mr 60 each)
    milu_cfg = scfg["sources"]["milu"]
    milu_folder = {"en": "English", "hi": "Hindi", "kn": "Kannada", "ta": "Tamil", "te": "Telugu", "mr": "Marathi"}
    milu_files = hf_list_files(milu_cfg["repo"], cfg=cfg)
    for lang, quota in milu_cfg["counts"].items():
        if quota <= 0:
            continue
        folder = milu_folder[lang]
        shards = sorted(f for f in milu_files if f.endswith(".parquet") and folder in f and "test" in f.lower())
        pool = []
        for shard in shards:
            p = hf_file(milu_cfg["repo"], shard, cache, cfg=cfg)
            for r in pq.read_table(p).to_pylist():
                q = clean(str(r.get("question") or ""))
                opts = [clean(str(r.get(f"option{i}") or "")) for i in range(1, 5)]
                ans_raw = str(r.get("target") or "").strip()
                letter_map = {"option1": "A", "option2": "B", "option3": "C", "option4": "D", "A": "A", "B": "B", "C": "C", "D": "D"}
                letter = letter_map.get(ans_raw) or letter_map.get(ans_raw.lower())
                if not q or not all(opts) or not letter:
                    continue
                prompt = f"{q}\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\nAnswer with the letter only."
                pool.append((prompt, letter))
        rng.shuffle(pool)
        for idx, (prompt, letter) in enumerate(pool[:quota]):
            toks = approx_tokens(prompt)
            items.append(
                {
                    "id": f"chat_milu_{lang}_{idx:03d}",
                    "modality": "llm_short",
                    "language": lang,
                    "source": "milu",
                    "kind": "mcq",
                    "licence": "CC BY 4.0 (gated)",
                    "input": prompt,
                    "reference": letter,
                    "prompt_tokens_est": toks,
                    "bucket": size_bucket(toks, [128, 512], ["<128", "128-512", "512-1024"]),
                }
            )
        log(f"  Chatbot MILU test {lang}: kept {min(quota, len(pool))}/{quota}")

    items = assign_splits(items, measure=cfg["splits"]["measure"], confirm=cfg["splits"]["confirm"], seed=int(cfg.get("seed", 42)))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "manifest.jsonl", items)
    # Also export ShareGPT replay format for bench/standard_bench.py
    sg_export = [
        {"id": it["id"], "conversations": [{"from": "human", "value": it["input"]}, {"from": "gpt", "value": it.get("reference") or "Answer."}]}
        for it in items
    ]
    (out_dir / "prompts_sharegpt.json").write_text(json.dumps(sg_export, ensure_ascii=False, indent=2), encoding="utf-8")
    return items


# ------------------------------------------------------------------ Socratic builder

def build_socratic(
    out_dir: Path,
    cache: Path,
    cfg: dict,
    *,
    socratic_bench_dir: Path | None = None,
    mrbench_dir: Path | None = None,
) -> list[dict]:
    """Build socratic/manifest.jsonl (SocraticBench sessions + MRBench turns + deduped MathDial test turns).

    Sources:
      - SocraticBench: https://github.com/GiovanniGatti/socratic-bench
      - MRBench: https://github.com/kaushal0494/UnifyingAITutorEvaluation
      - MathDial (test split): https://huggingface.co/datasets/eth-nlped/mathdial
    """
    scfg = cfg["modalities"]["socratic"]
    rng = random.Random(int(cfg.get("seed", 42)) + 40)
    items: list[dict] = []
    mrbench_questions: set[str] = set()

    # 1) SocraticBench seeds (350 sessions)
    if socratic_bench_dir and (socratic_bench_dir / "datasets" / "evaluation" / "seeds.json").is_file():
        seeds = json.loads((socratic_bench_dir / "datasets" / "evaluation" / "seeds.json").read_text(encoding="utf-8"))
        quota = scfg["sources"]["socratic_bench"]["counts"]["en"]
        for idx, seed_obj in enumerate(seeds[:quota]):
            toks = approx_tokens(json.dumps(seed_obj, ensure_ascii=False))
            items.append(
                {
                    "id": f"soc_session_{idx:03d}",
                    "modality": "socratic",
                    "language": "en",
                    "source": "socratic_bench",
                    "kind": "session",
                    "licence": "MIT (repo); LibreTexts passages",
                    "seed": seed_obj,
                    "bucket": size_bucket(toks, [1000, 4000], ["<1k", "1k-4k", ">4k"]),
                }
            )
        log(f"  Socratic SocraticBench: kept {min(quota, len(seeds))}/{quota}")

    # 2) MRBench conversations (192 turns)
    if mrbench_dir and mrbench_dir.is_dir():
        mr_files = list(mrbench_dir.rglob("*mrbench*.json")) + list(mrbench_dir.rglob("*MRBench*.json"))
        if mr_files:
            raw = json.loads(mr_files[0].read_text(encoding="utf-8"))
            convs = raw if isinstance(raw, list) else list(raw.values())
            quota = scfg["sources"]["mrbench"]["counts"]["en"]
            for idx, conv in enumerate(convs[:quota]):
                hist = conv.get("conversation_history") or conv.get("history") or ""
                mrbench_questions.add(clean(str(conv.get("question") or hist[:120])).lower())
                toks = approx_tokens(str(hist))
                items.append(
                    {
                        "id": f"soc_mrbench_{idx:03d}",
                        "modality": "socratic",
                        "language": "en",
                        "source": "mrbench",
                        "kind": "turn",
                        "licence": "CC BY 4.0",
                        "history": hist,
                        "human_annotations": conv.get("anno_llm_responses") or conv.get("annotations"),
                        "bucket": size_bucket(toks, [1000, 4000], ["<1k", "1k-4k", ">4k"]),
                    }
                )
            log(f"  Socratic MRBench: kept {min(quota, len(convs))}/{quota}")

    # 3) MathDial test split (158 turns, deduped against MRBench, max 2 cuts/dialogue)
    md_quota = scfg["sources"]["mathdial_test"]["counts"]["en"]
    md_test = hf_file("eth-nlped/mathdial", "test.jsonl", cache, cfg=cfg)
    raw_lines = [json.loads(l) for l in md_test.read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(raw_lines)
    got = 0
    for d in raw_lines:
        if got >= md_quota:
            break
        q_norm = clean(str(d.get("question") or "")).lower()
        if q_norm and q_norm in mrbench_questions:
            continue
        turns = [t.strip() for t in str(d.get("conversation") or "").split("|EOM|") if t.strip()]
        teacher_indices = [i for i, t in enumerate(turns) if i >= 1 and t.lower().startswith("teacher:")]
        for cut in teacher_indices[:2]:
            if got >= md_quota:
                break
            history = turns[:cut]
            ref = clean(turns[cut].split(":", 1)[1])
            toks = approx_tokens(" ".join(history))
            items.append(
                {
                    "id": f"soc_mathdial_{got:03d}",
                    "modality": "socratic",
                    "language": "en",
                    "source": "mathdial_test",
                    "kind": "turn",
                    "licence": "CC BY 4.0",
                    "question": d.get("question"),
                    "history": history,
                    "reference_next_turn": ref,
                    "bucket": size_bucket(toks, [1000, 4000], ["<1k", "1k-4k", ">4k"]),
                }
            )
            got += 1
    log(f"  Socratic MathDial test: kept {got}/{md_quota}")

    strat = tuple(scfg.get("stratify_by") or ("language", "kind"))
    items = assign_splits(items, measure=cfg["splits"]["measure"], confirm=cfg["splits"]["confirm"], stratify_by=strat, seed=int(cfg.get("seed", 42)))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "manifest.jsonl", items)
    return items


# ------------------------------------------------------------------ main

SOURCES_MD = """# Benchmark inputs: sources and licences (v1.1)

Internal benchmarking only. Do not redistribute, train on, or ship these files.

| Folder | Source | Licence |
| --- | --- | --- |
| audio/bodhan_asr_* & asr_long/* | Bodhan ASR-EVAL-500 v3 (bodhan-ai/asr-eval-500): DiarBench, FLEURS, Lahaja, Svarah, MUCS | Mixed CC BY 4.0 / MS Research Open Data (see LICENSES.md) |
| audio/svarah_* | AI4Bharat Svarah (ai4bharat/Svarah), test split | CC BY 4.0 (gated) |
| audio/fleurs_* | Google FLEURS (google/fleurs), test split | CC BY 4.0 |
| audio/indicvoices_* | AI4Bharat IndicVoices (ai4bharat/IndicVoices), valid split | CC BY 4.0 (gated) |
| audio/readnet_* | Pratham ReadNet (PrathamOrgAI/ReadNet): children aged 5-16 reading aloud | CC BY-NC 4.0 |
| pages/indicpages_* | Bodhan Indic OCR sample data (bodhan-ai/indic-ocr-sample-data, indicpages/) | Bodhan internal benchmark |
| pages/iiith_hw_* | Bodhan Indic OCR sample data (bodhan-ai/indic-ocr-sample-data, iiith_hw/) | Public handwritten test set (IIIT-H) |
| pages/omnidoc_* | OmniDocBench (opendatalab/OmniDocBench) | Research use only |
| pages/drawedumath_* | DrawEduMath (Heffernan-WPI-Lab/DrawEduMath) | CC BY-NC 4.0 |
| pages/wikisource_* | Hindi / Kannada / Tamil / Telugu / Marathi Wikisource scans + proofread text | Scans mostly public domain; text CC BY-SA |
| tts/* | MathDial train, FLEURS non-ASR, Sarvam TTS general benchmark, translated/hard cases | CC BY 4.0 / Sarvam eval terms / Ours |
| llm_short/* | ShareGPT V3, CohereLabs/aya_dataset (test: en, te), ai4bharat/MILU (test) | Internal / Apache 2.0 / CC BY 4.0 (gated) |
| socratic/* | SocraticBench seeds, MRBench, MathDial test (deduped) | MIT / CC BY 4.0 |
"""


def main():
    """CLI entry point: build selected benchmark datasets, assign stratified splits, and write manifests."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="Path to datasets.yaml (default: config/datasets.yaml)")
    ap.add_argument("--out", default=str(Path.home() / "tf-transfer" / "bench-inputs"))
    ap.add_argument("--cache", default=str(Path.home() / "tf-transfer" / "dataset-cache"))
    ap.add_argument(
        "--only",
        nargs="*",
        choices=[
            "bodhan_asr_eval",
            "svarah",
            "fleurs",
            "indicvoices",
            "readnet",
            "bodhan_indic_ocr",
            "omnidocbench",
            "drawedumath",
            "wikisource",
            "tts",
            "llm_short",
            "socratic",
        ],
    )
    ap.add_argument("--readnet-per-lang", type=int, default=None)
    ap.add_argument("--fleurs-per-lang", type=int, default=None)
    ap.add_argument("--drawedumath-n", type=int, default=None)
    ap.add_argument("--omnidoc-n", type=int, default=None)
    ap.add_argument("--wikisource-per-lang", type=int, default=None)
    ap.add_argument("--readnet-audio-col"), ap.add_argument("--readnet-text-col")
    ap.add_argument("--drawedumath-image-col")
    ap.add_argument("--sharegpt-path", type=Path, default=None)
    ap.add_argument("--tts-hard-cases", type=Path, default=None)
    ap.add_argument("--tts-translated-mathdial", type=Path, default=None)
    ap.add_argument("--socratic-bench-dir", type=Path, default=None)
    ap.add_argument("--mrbench-dir", type=Path, default=None)
    a = ap.parse_args()

    cfg = load_dataset_config(a.config)
    cache = Path(a.cache).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    out = Path(a.out).expanduser()
    out_audio = out / "audio"
    out_long = out / "asr_long"
    out_pages = out / "pages"
    refs_dir = out_pages / "refs"
    layouts_dir = out_pages / "layouts"
    for d in (out_audio, out_long, out_pages, refs_dir, layouts_dir):
        d.mkdir(parents=True, exist_ok=True)

    dedupe = DedupeTracker()
    fleurs_used_texts: dict[str, set[str]] = defaultdict(set)
    asr_items: list[dict] = []
    long_items: list[dict] = []
    ocr_items: list[dict] = []
    status = {}

    sharegpt_p = a.sharegpt_path or (out / "datasets" / "ShareGPT_V3_unfiltered_cleaned_split.json")
    steps = [
        ("bodhan_asr_eval", lambda: bodhan_asr_eval(a, out_audio, out_long, cache, asr_items, long_items, dedupe, cfg)),
        ("svarah", lambda: svarah_asr(out_audio, cache, asr_items, dedupe, cfg)),
        ("fleurs", lambda: fleurs_asr(a, out_audio, cache, asr_items, dedupe, fleurs_used_texts, cfg)),
        ("indicvoices", lambda: indicvoices_asr(out_audio, cache, asr_items, dedupe, cfg)),
        ("readnet", lambda: readnet(a, out_audio, cache, asr_items, dedupe, cfg)),
        ("bodhan_indic_ocr", lambda: bodhan_indic_ocr(out_pages, refs_dir, layouts_dir, cache, ocr_items, cfg)),
        ("omnidocbench", lambda: omnidocbench(a, out_pages, refs_dir, layouts_dir, cache, ocr_items, cfg)),
        ("drawedumath", lambda: drawedumath(a, out_pages, cache, ocr_items, cfg)),
        ("wikisource", lambda: wikisource(a, out_pages, refs_dir, ocr_items, cfg)),
        (
            "tts",
            lambda: build_tts(
                out / "tts",
                cache,
                fleurs_used_texts,
                cfg,
                hard_cases_path=a.tts_hard_cases,
                translated_mathdial_path=a.tts_translated_mathdial,
            ),
        ),
        ("llm_short", lambda: build_llm_short(out / "llm_short", cache, cfg, sharegpt_path=sharegpt_p)),
        (
            "socratic",
            lambda: build_socratic(
                out / "socratic",
                cache,
                cfg,
                socratic_bench_dir=a.socratic_bench_dir,
                mrbench_dir=a.mrbench_dir,
            ),
        ),
    ]

    for name, fn in steps:
        if a.only and name not in a.only:
            continue
        log(f"\n== {name}")
        try:
            fn()
            status[name] = "ok"
        except Exception as e:  # noqa: BLE001
            status[name] = f"FAILED: {e}"
            log(f"  !! {name} failed: {e}")

    if asr_items:
        asr_split = assign_splits(
            asr_items,
            measure=cfg["splits"]["measure"],
            confirm=cfg["splits"]["confirm"],
            seed=int(cfg.get("seed", 42)),
        )
        write_jsonl(out / "asr" / "manifest.jsonl", asr_split)
        # Keep audio/manifest.tsv updated for existing ASR runners (bench/served_asr.py & bench/asr_bench.py).
        lines = [f"{Path(it['input']).name}\t{it['language']}\t{it['reference']}" for it in asr_split]
        (out_audio / "manifest.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if long_items:
        write_jsonl(out_long / "manifest.jsonl", long_items)
    if ocr_items:
        ocr_split = assign_splits(
            ocr_items,
            measure=cfg["splits"]["measure"],
            confirm=cfg["splits"]["confirm"],
            seed=int(cfg.get("seed", 42)),
        )
        write_jsonl(out / "ocr" / "manifest.jsonl", ocr_split)

    (out / "SOURCES.md").write_text(SOURCES_MD, encoding="utf-8")
    log("\n== summary")
    for k, v in status.items():
        log(f"  {k:18s} {v}")
    log(f"  ASR core: {len(asr_items)} | ASR long (>30s): {len(long_items)} | OCR: {len(ocr_items)}")


if __name__ == "__main__":
    main()
