"""Convert speech inputs and validate the clip format used by the upload benchmark."""
import io
import wave
from dataclasses import dataclass
from pathlib import Path

from bench.evidence.records import file_sha256
from bench.workloads.asr.scoring import norm_words

MAX_AUDIO_S = 30


def to_wav16k(data: bytes | Path, dst: Path) -> float:
    """Decode any soundfile-readable audio, write 16 kHz mono WAV, return seconds."""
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
    sf.write(str(dst), wav, 16000)
    return len(wav) / 16000


@dataclass(frozen=True)
class Clip:
    path: Path
    language: str
    reference: str
    seconds: float
    digest: str


def load_clips(manifest):
    clips = []
    skipped = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        name, language, reference = line.split("\t", 2)
        path = manifest.parent / name
        with wave.open(str(path)) as audio:
            seconds = audio.getnframes() / audio.getframerate()
            supported = (
                audio.getnchannels(),
                audio.getframerate(),
                audio.getsampwidth(),
            ) == (1, 16000, 2)
        if not supported or not 0 < seconds <= MAX_AUDIO_S or not norm_words(reference):
            skipped += 1
            continue
        clips.append(
            Clip(
                path,
                language,
                reference,
                seconds,
                file_sha256(path),
            )
        )
    if not clips:
        raise ValueError(
            "manifest needs labeled mono 16 kHz PCM16 WAV files up to 30 s"
        )
    return clips, skipped
