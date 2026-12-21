"""Prepare pinned Voice Arena public test sets for the served ASR benchmark."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from bench.evidence.records import file_sha256
from bench.workloads.asr.inputs import MAX_AUDIO_S, to_wav16k


@dataclass(frozen=True)
class Dataset:
    repo: str
    revision: str
    language: str


DATASETS = {
    "monsoon": Dataset(
        "VoiceArena/MonsoonASR-Open-ASR-leaderboard-hi-IN",
        "a4b7375e9adea16c16100295976cdb0aabd9fb6d",
        "hi",
    ),
    "entity": Dataset(
        "VoiceArena/Entity_ASR_Dataset",
        "7f6d570ae8d1650b6d4c68839416d6ec77711841",
        "en",
    ),
}


def prepare(name, out):
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    dataset = DATASETS[name]
    snapshot = Path(
        snapshot_download(
            dataset.repo,
            repo_type="dataset",
            revision=dataset.revision,
            allow_patterns="data/*.parquet",
        )
    )
    out.mkdir(parents=True, exist_ok=False)
    metadata = []
    manifest = []
    for shard in sorted((snapshot / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                if name == "entity" and row["accent"] != "indian":
                    continue
                clip_id = str(row["id"])
                wav = out / f"{len(metadata):04}.wav"
                duration = to_wav16k(row["audio"]["bytes"], wav)
                record = {
                    "id": clip_id,
                    "clip": file_sha256(wav),
                    "duration_s": duration,
                    "eligible": 0 < duration <= MAX_AUDIO_S,
                }
                if name == "monsoon":
                    record["lattice"] = row["lattice"]
                    reference = " ".join(span[0] for span in row["lattice"])
                else:
                    reference = row["text"]
                    for key in (
                        "text",
                        "sentence_id",
                        "entities",
                        "accent",
                        "gender",
                        "domain",
                        "speaker_id",
                    ):
                        record[key] = row[key]
                    record["difficulty"] = row.get("difficulty", "unspecified")
                metadata.append(record)
                if record["eligible"]:
                    manifest.append(
                        "\t".join(
                            (wav.name, dataset.language, " ".join(reference.split()))
                        )
                    )
    if not manifest:
        raise ValueError("no eligible clips")
    (out / "metadata.json").write_text(
        json.dumps(
            {"dataset": dataset.repo, "revision": dataset.revision, "clips": metadata},
            ensure_ascii=False,
        )
    )
    (out / "manifest.tsv").write_text("\n".join(manifest) + "\n")
    print(f"{name}: {len(manifest)} eligible of {len(metadata)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.out)
