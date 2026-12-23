"""Export one complete OmniDocBench pass for the upstream end-to-end evaluator."""

import argparse
import json
import shutil
from pathlib import Path

from bench.evidence.records import file_sha256


def export(report_path, snapshot, workers, pass_number, out):
    report = json.loads(report_path.read_text())
    annotations = snapshot / "OmniDocBench.json"
    if report["source"].get("annotation_sha256") != file_sha256(annotations):
        raise ValueError("annotation revision differs from benchmark run")
    manifest = report["manifest"]
    first = (pass_number - 1) * len(manifest)
    level = next((row for row in report["levels"] if row["workers"] == workers), None)
    if pass_number < 1 or level is None or first + len(manifest) > level["planned"]:
        raise ValueError("selected worker level or full pass was not planned")
    directory = report_path.parent / report["artifacts"] / f"workers-{workers}"
    rows = list(
        map(json.loads, (directory / "requests.jsonl").read_text().splitlines())
    )
    predictions = {}
    for row in rows:
        index = row["index"] - first
        if 0 <= index < len(manifest) and row["ok"]:
            page = manifest[index]["page_id"]
            if page != row["page_id"]:
                raise ValueError("manifest and request page IDs differ")
            predictions[page] = directory / f"{row['index']}.md"
    if len(predictions) != len(manifest):
        raise ValueError(
            f"only {len(predictions)}/{len(manifest)} pages completed in this pass"
        )
    subset = [
        r
        for r in json.loads(annotations.read_text())
        if r["page_info"]["image_path"] in predictions
    ]
    paths = [Path(name).with_suffix(".md") for name in predictions]
    if (
        len(subset) != len(manifest)
        or len(set(paths)) != len(paths)
        or any(p.is_absolute() or ".." in p.parts for p in paths)
    ):
        raise ValueError("missing annotation or ambiguous output path")
    out.mkdir(parents=True, exist_ok=False)
    for path, source in zip(paths, predictions.values()):
        dest = out / "predictions" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    (out / "OmniDocBench.json").write_text(json.dumps(subset, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--workers", required=True, type=int)
    p.add_argument("--pass-number", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    export(a.report, a.snapshot, a.workers, a.pass_number, a.out)
