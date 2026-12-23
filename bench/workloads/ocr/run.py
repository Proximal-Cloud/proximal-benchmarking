"""Benchmark native IndicOCR replicas on a directory or a labeled OmniDocBench snapshot."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from bench.core.config import load_yaml, resolve_model_dir
from bench.core.hardware import GpuSampler
from bench.core.metrics import summarize
from bench.evidence.records import measurement, publish_traces, run_record, write_result
from bench.workloads.ocr.inputs import load_pages, markdown_artifacts, text_score
from bench.workloads.ocr.scoring import checks
from bench.workloads.ocr.workers import run_level


def coverage(jobs, records):
    groups = defaultdict(Counter)
    for index, page in jobs:
        counts = groups[page.language, page.source]
        counts["planned"] += 1
        if index in records:
            counts["issued"] += 1
            counts["completed"] += int(records[index]["ok"])
    return [
        {
            "language": lang,
            "source": source,
            **{key: c[key] for key in ("planned", "issued", "completed")},
        }
        for (lang, source), c in sorted(groups.items())
    ]


def save_requests(output, jobs, records, refs):
    totals = {}
    output.mkdir()
    with (output / "requests.jsonl").open("x") as log:
        for i, row in sorted(records.items()):
            page = jobs[i][1]
            row.update(
                index=i,
                page_id=page.page_id,
                language=page.language,
                source=page.source,
            )
            if row["ok"]:
                prediction = row.pop("prediction")
                row.update(
                    blocks=len(prediction["blocks"]),
                    chars=len(prediction["markdown"]),
                    markdown_artifacts=markdown_artifacts(prediction["markdown"]),
                )
                prefix = output / str(i)
                prefix.with_suffix(".md").write_text(prediction["markdown"])
                prefix.with_suffix(".json").write_text(
                    json.dumps(prediction, ensure_ascii=False)
                )
                if page.page_id in refs:
                    row["quality"] = text_score(refs[page.page_id], prediction)
                    for key, value in row["quality"].items():
                        totals[key] = totals.get(key, 0) + value
            print(json.dumps(row, ensure_ascii=False), file=log)
    return totals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default="bodhan-ai/indic-ocr")
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pages-dir", type=Path)
    inputs.add_argument("--omnidoc-snapshot", type=Path)
    ap.add_argument("--workers", default="1,2,4,8")
    count = ap.add_mutually_exclusive_group()
    count.add_argument(
        "--passes",
        type=int,
        help="repeat the same complete workload at every worker count",
    )
    count.add_argument("--pages-per-worker", type=int, default=25)
    ap.add_argument(
        "--page-list",
        type=Path,
        help="UTF-8 file with one exact page ID per line, in workload order",
    )
    ap.add_argument("--limit-pages", type=int)
    ap.add_argument("--worker-timeout-s", type=float, default=300)
    ap.add_argument(
        "--crop-batch-size", type=int, help="crops per native recognizer generate call"
    )
    ap.add_argument(
        "--checkpoint-decoder",
        action="store_true",
        help="decode generated IDs with the IndicOCR checkpoint tokenizer.json",
    )
    ap.add_argument("--profile-stages", action="store_true")
    ap.add_argument("--parser-kwargs", default="{}")
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--out", default="results/ocr.json")
    a = ap.parse_args()
    workers = list(map(int, a.workers.split(",")))
    if (
        min(workers) < 1
        or len(set(workers)) != len(workers)
        or any(
            x is not None and x <= 0
            for x in (
                a.passes,
                a.pages_per_worker,
                a.limit_pages,
                a.worker_timeout_s,
                a.crop_batch_size,
            )
        )
        or not math.isfinite(a.worker_timeout_s)
    ):
        ap.error("worker counts must be distinct and limits must be positive")
    pages, refs, source = load_pages(
        a.pages_dir, a.omnidoc_snapshot, a.limit_pages, a.page_list
    )
    if a.passes and max(workers) > len(pages) * a.passes:
        ap.error("each worker needs a measured page")
    repo = resolve_model_dir(a.repo)
    kwargs = json.loads(a.parser_kwargs)
    limit = load_yaml("spec.yaml")["slo"]["ocr_page_latency_p95_s"]
    run = run_record(
        "OCR page latency",
        {"latency_p95_s_max": limit, "all_pages_complete": True},
        {
            "workers": workers,
            "passes": a.passes,
            "pages_per_worker": a.pages_per_worker,
            "worker_timeout_s": a.worker_timeout_s,
        },
    )
    manifest = [asdict(p) for p in pages]
    digest = hashlib.sha256(
        json.dumps(
            [{k: v for k, v in row.items() if k != "path"} for row in manifest],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    report = {
        "bench": "ocr",
        "run": run,
        "repo": repo,
        "parser_kwargs": kwargs,
        "n_inputs": len(pages),
        "workload_sha256": digest,
        "source": source,
        "input_origin": "placeholder" if any(Path(page.path).name.startswith("synthetic_") for page in pages) else ("omnidoc" if a.omnidoc_snapshot else "pages"),
        "manifest": manifest,
        "profile_stages": a.profile_stages,
        "decoder": "checkpoint" if a.checkpoint_decoder else "processor",
        "warmup_page_id": pages[0].page_id,
        "levels": [],
        "measurements": [],
        "samples": [],  # a few page outputs for the web app's detailed-results page
    }
    artifacts = Path(a.out).parent / (Path(a.out).stem + "-" + run["id"])
    artifacts.mkdir(parents=True, exist_ok=False)
    report["artifacts"] = artifacts.name
    gpu = (
        None
        if kwargs.get("device") == "cpu"
        else GpuSampler(
            [a.gpu] if a.gpu is not None else None, physical_xpu_ids=a.gpu is not None
        ).start()
    )
    try:
        for w in workers:
            planned = len(pages) * a.passes if a.passes else w * a.pages_per_worker
            jobs = [(i, pages[i % len(pages)]) for i in range(planned)]
            records, start, end, reason, runtimes = run_level(
                repo,
                kwargs,
                jobs,
                w,
                a.worker_timeout_s,
                pages[0].path,
                a.profile_stages,
                a.crop_batch_size,
                a.checkpoint_decoder,
            )
            wall = end - start
            totals = save_requests(artifacts / f"workers-{w}", jobs, records, refs)
            ok = [r for r in records.values() if r["ok"]]
            for i, row in sorted(records.items()):
                page_path = jobs[i][1].path
                if row["ok"] and len(report["samples"]) < 8 and page_path not in {x["page"] for x in report["samples"]}:
                    text = (artifacts / f"workers-{w}" / f"{i}.md").read_text()[:3000]
                    report["samples"].append({"page": page_path, "output": text, "latency_s": row["latency_s"]})
            latency = summarize(r["latency_s"] for r in ok)
            on_time = sum(r["latency_s"] <= limit for r in ok)
            unique = len({r["page_id"] for r in records.values()})
            level = {
                "workers": w,
                "planned": planned,
                "issued": len(records),
                "unique_issued": unique,
                "unique_complete": len({r["page_id"] for r in ok}),
                "pages": len(ok),
                "wall_s": wall,
                "timed_start_unix": start,
                "timed_end_unix": end,
                "pages_per_s": len(ok) / wall if wall else 0,
                "on_time_pages_per_s": on_time / wall if wall else 0,
                "on_time": on_time,
                "latency_s": latency,
                "stop_reason": reason,
                "blocks_per_page": summarize(r["blocks"] for r in ok).get("mean"),
                "chars_per_page": summarize(r["chars"] for r in ok).get("mean"),
                "errors": len(records) - len(ok),
                "error_samples": sorted(
                    {r["error"] for r in records.values() if not r["ok"]}
                )[:3],
                "gpu": gpu.window(start, end) if gpu else None,
                "quality": totals,
                "runtime_by_worker": runtimes,
                "coverage": coverage(jobs, records),
            }
            for stage in ("layout_s", "recognition_s"):
                if a.profile_stages:
                    level[stage] = summarize(r[stage] for r in ok)
            if totals.get("reference_chars"):
                totals["region_cer"] = (
                    totals["character_edits"] / totals["reference_chars"]
                )
            report["levels"].append(level)
            report["measurements"].append(
                measurement(
                    f"{w} workers",
                    len(records),
                    len(ok),
                    wall,
                    planned=planned,
                    unique_inputs=unique,
                    unit="pages",
                    checks=checks(level, limit),
                    stop_reason=reason,
                )
            )
            write_result(a.out, report, checkpoint=True)
            print(
                f"workers={w} planned={planned} issued={len(records)} complete={len(ok)} on_time={on_time} stop={reason}",
                flush=True,
            )
            if reason != "page_limit":
                raise SystemExit(f"OCR stopped: {reason}. Partial results saved in {a.out}")
    finally:
        if gpu:
            gpu.stop()
        if report["levels"]:
            publish_traces(a.out, report)


if __name__ == "__main__":
    main()
