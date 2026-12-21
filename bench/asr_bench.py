#!/usr/bin/env python3
"""Speech-to-text benchmark for Bodhan Indic-Transcribe (spec line 1: 10 min/day).

Measures, on one GPU:
  * batch-1 latency per utterance (what a student waits for after speaking)
  * throughput at several batch sizes, as RTFx = seconds of audio transcribed
    per second of GPU time (the number the cost report uses)
  * peak GPU memory, mean utilisation, power
  * WER / CER when reference transcripts are available

Input: either a manifest TSV (path<TAB>lang<TAB>reference) such as the one the
TTS benchmark writes, or a folder of WAVs plus --lang. Short clips are joined
into ~20 s utterances (the model's sweet spot; it accepts up to 30 s per pass).

Backends:
  nemo  The repo's NeMo checkpoint; batches clips (fastest). Needs nemo_toolkit[asr].
  hf    The repo's own Python class; one clip at a time (no NeMo needed).

Run in the ASR venv:
  python bench/asr_bench.py --model-dir bodhan-ai/indic-transcribe-core \
      --manifest /data/tokenfactory/bench-inputs/tts_wavs/manifest.tsv --gpu 2
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence.records import digest
from common import file_sha256, GpuSampler, measurement, run_record, load_yaml, edit_distance, summarize, write_result, resolve_model_dir  # noqa: E402


def read_inputs(a):
    items = []
    if a.manifest:
        base = Path(a.manifest).resolve().parent
        for line in Path(a.manifest).read_text(encoding="utf-8").splitlines():
            if line.strip():
                parts = line.split("\t")
                path = parts[0] if Path(parts[0]).is_absolute() else str(base / parts[0])  # relative = next to manifest
                items.append((path, parts[1] if len(parts) > 1 else a.lang, parts[2] if len(parts) > 2 else None))
    else:
        refs = {}
        ref_file = Path(a.audio_dir) / "refs.tsv"
        if ref_file.exists():
            for line in ref_file.read_text(encoding="utf-8").splitlines():
                if "\t" in line:
                    name, txt = line.split("\t", 1)
                    refs[name] = txt
        for p in sorted(Path(a.audio_dir).glob("*.wav")):
            items.append((str(p), a.lang, refs.get(p.name)))
    if not items:
        sys.exit("no audio found: pass --manifest or --audio-dir with .wav files")
    return items


def make_utterances(items, out_dir: Path, target_s: float, max_s: float = 29.0):
    """Join same-language clips (16 kHz mono) into ~target_s utterances."""
    import numpy as np
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    by_lang: dict[str, list] = {}
    for path, lang, ref in items:
        by_lang.setdefault(lang, []).append((path, ref))
    utts = []
    for lang, clips in by_lang.items():
        buf, refs, n = [], [], 0
        for i, (path, ref) in enumerate(clips + clips):  # loop twice so short sets still fill
            wav, sr = sf.read(path, dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000:
                idx = np.linspace(0, len(wav) - 1, int(len(wav) * 16000 / sr))
                wav = np.interp(idx, np.arange(len(wav)), wav).astype("float32")
            wav = wav[: int(max_s * 16000)]
            cur = sum(len(b) for b in buf) / 16000
            if buf and cur + len(wav) / 16000 > max_s:
                utts.append(_flush(out_dir, lang, n, buf, refs)); n += 1; buf, refs = [], []
            buf += [wav, np.zeros(int(0.4 * 16000), dtype="float32")]
            refs.append(ref)
            if sum(len(b) for b in buf) / 16000 >= target_s:
                utts.append(_flush(out_dir, lang, n, buf, refs)); n += 1; buf, refs = [], []
        if buf:
            utts.append(_flush(out_dir, lang, n, buf, refs))
    return utts


def _flush(out_dir, lang, n, buf, refs):
    import numpy as np
    import soundfile as sf

    wav = np.concatenate(buf)
    p = out_dir / f"utt_{lang}_{n:03d}.wav"
    sf.write(p, wav, 16000)
    ref = " ".join(r for r in refs if r) if all(refs) else None
    return {"path": str(p), "lang": lang, "ref": ref, "audio_s": len(wav) / 16000}


def norm_words(s: str) -> list[str]:
    s = "".join(ch for ch in unicodedata.normalize("NFC", s) if not unicodedata.category(ch).startswith("P"))
    return s.lower().split()


class Backend:
    def __init__(self, kind: str, model_dir: str, device: str, dtype=None):
        model_dir = resolve_model_dir(model_dir)
        self.kind, self.model_dir = kind, model_dir
        if kind == "nemo":
            if dtype is not None:
                raise ValueError("explicit parameter dtype requires the HF backend")
            sys.path.insert(0, f"{model_dir}/nemo")
            from load_nemo import load_nemo_model  # ships inside the model repo
            self.model = load_nemo_model(model_dir)
            self.model.to(device).eval()
        else:
            sys.path.insert(0, model_dir)
            from indic_transcribe import IndicTranscribe  # ships inside the model repo
            loader_options = {"device": device}
            if dtype is not None:
                loader_options["dtype"] = dtype
            self.model = IndicTranscribe.from_pretrained(model_dir, **loader_options)

    def transcribe(self, paths: list[str], lang: str, batch_size: int) -> list[str]:
        if self.kind == "nemo":
            kw = dict(source_lang=lang, target_lang=lang, pnc="yes", batch_size=batch_size)
            try:
                hyps = self.model.transcribe(paths, verbose=False, **kw)
            except TypeError:  # older NeMo: no `verbose`
                hyps = self.model.transcribe(paths, **kw)
            if isinstance(hyps, tuple):
                hyps = hyps[0]
            return [getattr(h, "text", h) for h in hyps]
        return [self.model(p, lang=lang) for p in paths]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default="bodhan-ai/indic-transcribe-core")
    ap.add_argument("--backend", choices=["nemo", "hf"], default="nemo")
    ap.add_argument("--manifest", default=None, help="TSV path<TAB>lang<TAB>reference")
    ap.add_argument("--audio-dir", default=None, help="folder of .wav (optional refs.tsv: name<TAB>text)")
    ap.add_argument("--lang", default="hi", help="language for --audio-dir inputs")
    ap.add_argument("--utt-seconds", type=float, default=20.0, help="join clips into utterances of this length")
    ap.add_argument("--work-dir", default=os.path.join(os.environ.get("INPUTS", "/data/tokenfactory/bench-inputs"), "asr_utts"))
    ap.add_argument("--latency-n", type=int, default=30, help="utterances timed one at a time")
    ap.add_argument("--batch-sizes", default="1,8,16,32,64")
    ap.add_argument("--throughput-audio-min", type=float, default=30.0, help="minutes of audio per batch-size run")
    ap.add_argument("--device", choices=["cuda", "xpu", "cpu"], default=None,
                    help="inference device (default: detected CUDA, XPU, or CPU)")
    ap.add_argument("--gpu", type=int, default=None, help="physical GPU ID for telemetry")
    ap.add_argument("--out", default="results/asr.json")
    a = ap.parse_args()

    limit = load_yaml("spec.yaml")["slo"]["asr_latency_p95_s"]
    run = run_record("ASR batch-1 latency and transcription", {"latency_p95_s_max": limit},
                     {"latency_samples": a.latency_n, "throughput_audio_min_per_batch": a.throughput_audio_min})
    import torch

    device = a.device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        else:
            device = "cpu"
    accelerator = getattr(torch, device, None) if device != "cpu" else None
    if device != "cpu" and (accelerator is None or not accelerator.is_available()):
        ap.error(f"{device} is not available")
    print(f"[device] {device}")

    inputs = read_inputs(a)
    workload = digest([a.utt_seconds, [(file_sha256(path), lang, ref) for path, lang, ref in inputs]])
    utts = make_utterances(inputs, Path(a.work_dir), a.utt_seconds)
    print(f"[inputs] {len(utts)} utterances, {sum(u['audio_s'] for u in utts) / 60:.1f} min of audio")

    if not utts:
        ap.error("no audio utterances were prepared")
    t = time.perf_counter()
    be = Backend(a.backend, a.model_dir, device)
    load_s = time.perf_counter() - t
    be.transcribe([utts[0]["path"]], utts[0]["lang"], 1)  # warm-up
    if accelerator:
        accelerator.reset_peak_memory_stats()
    gpu = GpuSampler([a.gpu] if a.gpu is not None else None).start() if accelerator else None

    # 1) batch-1 latency + quality
    lat, errs_w, errs_c, ref_w, ref_c = [], 0, 0, 0, 0
    latency_inputs = list(utts)
    random.Random(0).shuffle(latency_inputs)
    latency_inputs = (latency_inputs * (a.latency_n // len(utts) + 1))[: a.latency_n]
    quality = {}
    samples = []                      # a few reference/output pairs for the detailed-results page
    latency_start = time.perf_counter()
    for u in latency_inputs:
        if accelerator:
            accelerator.synchronize()
        s = time.perf_counter()
        hyp = be.transcribe([u["path"]], u["lang"], 1)[0]
        if accelerator:
            accelerator.synchronize()
        lat.append(time.perf_counter() - s)
        if u["ref"]:
            rw, hw = norm_words(u["ref"]), norm_words(hyp)
            word_errors = edit_distance(rw, hw)
            errs_w += word_errors
            ref_w += len(rw)
            rc, hc = list("".join(rw)), list("".join(hw))
            char_errors = edit_distance(rc, hc)
            errs_c += char_errors
            ref_c += len(rc)
            counts = quality.setdefault(u["lang"], Counter())
            counts.update(samples=1, word_errors=word_errors, reference_words=len(rw),
                          char_errors=char_errors, reference_chars=len(rc))
            if len(samples) < 10:
                samples.append({"audio": u["path"], "lang": u["lang"], "reference": u["ref"], "output": hyp,
                                "wer": word_errors / max(1, len(rw)), "cer": char_errors / max(1, len(rc)), "latency_s": lat[-1]})
    print(f"[latency] batch-1 p50 {summarize(lat)['p50']:.3f}s p95 {summarize(lat)['p95']:.3f}s "
          f"for ~{a.utt_seconds:.0f}s utterances")

    latency = summarize(lat)
    evidence = measurement("batch-1 latency", len(latency_inputs), len(lat), time.perf_counter() - latency_start,
                           planned=a.latency_n, unique_inputs=len({u["path"] for u in latency_inputs}),
                           unit="utterances", checks={"latency": latency["p95"] <= limit}, stop_reason="sample_limit")
    measurements = [evidence]
    # 2) throughput per batch size
    levels = []
    for bs in [int(x) for x in a.batch_sizes.split(",")]:
        if a.backend == "hf" and bs > 1:
            print(f"[throughput] hf backend has no batching; skipping batch {bs}")
            continue
        by_lang: dict[str, list] = {}
        for u in utts:
            by_lang.setdefault(u["lang"], []).append(u)
        reps = max(1, int(a.throughput_audio_min * 60 / sum(u["audio_s"] for u in utts)) + 1)
        audio = 0.0
        completed = 0
        if accelerator:
            accelerator.synchronize()
        t0w, s = time.time(), time.perf_counter()
        for lang, us in by_lang.items():
            paths = [u["path"] for u in us] * reps
            outputs = be.transcribe(paths, lang, bs)
            if len(outputs) != len(paths):
                raise RuntimeError(f"ASR returned {len(outputs)} transcriptions for {len(paths)} inputs")
            completed += len(outputs)
            audio += sum(u["audio_s"] for u in us) * reps
        if accelerator:
            accelerator.synchronize()
        wall = time.perf_counter() - s
        lv = {"batch_size": bs, "utterances": len(utts) * reps, "unique_inputs": len(utts), "audio_s": audio, "wall_s": wall, "rtfx": audio / wall,
              "gpu": gpu.window(t0w, time.time()) if gpu else None}
        measurements.append(measurement(f"batch {bs} throughput", len(utts) * reps, completed, wall,
                                        planned=len(utts) * reps, unique_inputs=len(utts), unit="utterances",
                                        checks={"all_transcribed": completed == len(utts) * reps},
                                        stop_reason="audio_budget"))
        levels.append(lv)
        print(f"[throughput] batch {bs:3d}: RTFx {lv['rtfx']:.0f} ({audio / 60:.1f} min audio in {wall:.1f}s)")
    if gpu:
        gpu.stop()

    write_result(a.out, {
        "workload_sha256": workload,
        "manifest_sha256": file_sha256(a.manifest) if a.manifest else None,
        "input_origin": "synthetic" if "tts_wavs" in str(a.manifest) else "audio",
        "bench": "asr", "run": run, "measurements": measurements, "backend": a.backend, "device": device, "model_dir": be.model_dir, "load_s": load_s,
        "utterance_s": a.utt_seconds, "latency_batch1_s": latency,
        "latency_samples_by_language": dict(Counter(u["lang"] for u in latency_inputs)),
        "unique_source_clips": len({path for path, _, _ in inputs}), "quality_by_language": quality,
        "wer": errs_w / ref_w if ref_w else None, "cer": errs_c / ref_c if ref_c else None,
        # The web app's detailed-results page reads these two: rates per language and a few sample outputs.
        "quality_by_lang": {l: {"wer": q["word_errors"] / q["reference_words"] if q["reference_words"] else None,
                                "cer": q["char_errors"] / q["reference_chars"] if q["reference_chars"] else None,
                                "ref_words": q["reference_words"]} for l, q in quality.items()},
        "samples": samples,
        "throughput": levels, "peak_mem_gib": accelerator.max_memory_allocated() / 2 ** 30 if accelerator else None,
    })


if __name__ == "__main__":
    main()
