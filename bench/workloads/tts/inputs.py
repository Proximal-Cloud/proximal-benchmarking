"""Prompt identities, reproducible workloads and playback measurements."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from bench.workloads.tts.texts import SAMPLES


def load_texts(path: str | None):
    if not path:
        return SAMPLES
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            lang, spk, text = line.split("\t", 2)
            rows.append((lang, spk, text))
    return rows


@dataclass(frozen=True)
class Prompt:
    language: str
    speaker: str
    text: str
    seed: int
    prompt_id: str = ""
    entities: tuple = ()


def identity(language, speaker, text):
    key = json.dumps([language, speaker, text], ensure_ascii=False)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def workload(texts=None, manifest=None):
    if manifest:
        rows = [
            json.loads(line)
            for line in Path(manifest).read_text().splitlines()
            if line.strip()
        ]
        prompts = [
            Prompt(
                **{
                    k: row[k]
                    for k in ("language", "speaker", "text", "seed", "prompt_id")
                },
                entities=tuple(row.get("entities", ())),
            )
            for row in rows
        ]
    else:
        original = {row: 1000 + i for i, row in enumerate(SAMPLES)}
        prompts = []
        for row in load_texts(texts):
            key = identity(*row)
            prompts.append(Prompt(*row, original.get(row, int(key[:7], 16)), key))
    if any(
        not p.prompt_id or not p.text.strip() or not isinstance(p.seed, int)
        for p in prompts
    ):
        raise ValueError("each prompt needs text, a stable ID and an integer seed")
    if len({p.prompt_id for p in prompts}) != len(prompts):
        raise ValueError("duplicate prompt ID")
    return prompts


def playback(trace, buffer_s, onset_sample, rate):
    """Replay a work-conserving audio player and locate the audible sample."""
    received = 0
    start = end = audible = None
    gaps = []
    for index, (arrival, samples) in enumerate(trace):
        before = received
        received += samples
        if start is None:
            if received / rate < buffer_s and index + 1 < len(trace):
                continue
            start = arrival
            before = 0
        elif arrival > end:
            gaps.append(arrival - end)
        chunk_start = max(arrival, end or 0)
        if onset_sample is not None and before <= onset_sample < received:
            audible = chunk_start + (onset_sample - before) / rate
        end = chunk_start + (received - before) / rate
    return {
        "playback_start_s": start,
        "audible_start_s": audible,
        "stall_s": sum(gaps),
        "stall_count": len(gaps),
        "longest_stall_s": max(gaps, default=0),
    }


def speech_onset(wav, rate):
    """First 20 ms frame above -40 dBFS RMS (an energy proxy for speech)."""
    import numpy as np

    frame = rate // 50
    for i in range(0, len(wav), frame):
        if np.mean(np.square(wav[i : i + frame], dtype=np.float64)) >= 1e-4:
            return i
    return None
