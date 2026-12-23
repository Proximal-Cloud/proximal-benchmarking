"""Render all public study formats from the same sanitized numeric rows."""
import argparse
import csv
import json
import math
from html import escape
from pathlib import Path

from bench.evidence.records import digest, save_json
from bench.reporting.decision import SCORER_VERSION, selections, tutor_rows
from bench.reporting.media import media_rows

WORKLOADS = {"llm_sessions": "llm", "served_asr": "asr", "tts_waveform": "tts", "ocr": "ocr"}


def ledger_faults(path, workloads):
    """Faults have no load denominator. Keep them separate from completed sweeps."""
    if not path:
        return []
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        if not {"trial", "outcome", "workload"} <= set(reader.fieldnames or []):
            raise ValueError("ledger needs trial, outcome and workload columns")
        return sorted({f"{r['workload']} trial {int(r['trial'])}" for r in reader
                       if r["outcome"] == "fault" and r["workload"] in workloads})


def collect(paths, price=None, tpot_ms=None, ledger=None):
    rows, sources, seen = [], [], set()
    for path in paths:
        data = json.loads(Path(path).read_text())
        run = data.get("run", {})
        workload = data.get("bench")
        if workload == "llm_sessions":
            points = list(tutor_rows(data, price, tpot_ms))
        elif workload in WORKLOADS:
            points = list(media_rows(data))
        else:
            raise ValueError(f"{path}: expected tutoring, served ASR, live TTS or OCR results")
        if not points:
            raise ValueError(f"{path}: no load records")
        source = digest(data)
        if run.get("input_origin") == "demo":
            for point in points:
                point["status"] = "smoke only"
        for point in points:
            if point["load_id"] in seen:
                raise ValueError(f"duplicate load {point['load_id']}")
            seen.add(point["load_id"])
            point.update(workload=workload, source_sha256=source,
                         target=data.get("target_name"), gpu_count=(data.get("target") or {}).get("gpus")
                         if isinstance(data.get("target"), dict) else None,
                         tpot_ms=point["policy"].get("llm_tpot_p95_ms"),
                         input_origin=data.get("input_origin") or run.get("input_origin"))
        chosen = selections(points) if workload == "llm_sessions" and run.get("input_origin") != "demo" else {}
        for point in points:
            point["selected_for"] = ", ".join(k for k, v in chosen.items() if v == point["load_id"])
        sources.append(dict(sha256=source, workload=workload, selections=chosen,
                            recorded_policy=run.get("criteria"), model_revision=run.get("model_revision"),
                            code_revision=run.get("code_revision"), seed=data.get("seed"),
                            input_sha256=run.get("workload_sha256") or run.get("manifest_sha256")))
        rows.extend(points)
    faults = ledger_faults(ledger, {WORKLOADS[r["workload"]] for r in rows})
    key = digest([SCORER_VERSION, sources, [r["policy"] for r in rows], price, faults])
    return dict(schema_version=1, scorer_version=SCORER_VERSION, study_id=key,
                usd_per_gpu_hour=price, sources=sources, rows=rows, faults=faults)


def display(v):
    if v is None:
        return "–"
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def publish(study, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = study["rows"]
    save_json(output/"manifest.json", study)
    cols = list(dict.fromkeys(k for row in rows for k in row if k not in ("policy", "client_details")))
    with (output/"loads.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(row["status"] == "qualified" for row in rows)
    heading = f"{passed} of {len(rows)} loads meet the timing checks"
    note = ("Each selection applies to one sweep. Cost uses the highest qualified output rate. "
            "Timing alone cannot establish output quality. A dash indicates unavailable evidence.")
    if study["usd_per_gpu_hour"] is not None:
        note += f" GPU price assumption is USD {study['usd_per_gpu_hour']:g} per card-hour."
    if study["faults"]:
        note += " Faults in the supplied ledger, outside the load count: " + ", ".join(study["faults"]) + "."
    markdown = [f"# {heading}", "", note.replace(". ", ".\n"), "", "[Full evidence](manifest.json) · [Load data](loads.csv)", ""]
    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
            f'<title>{heading}</title><style>body{{font:16px system-ui;color:#183748;margin:4%}}'
            'div{overflow:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums}'
            'th,td{padding:.5em;text-align:right;border-bottom:1px solid #ccd7df;white-space:nowrap}'
            'td:first-child{text-align:left}summary{cursor:pointer;color:#00635d}</style>',
            f'<h1>{heading}</h1><p>{note}</p><a href="manifest.json">Full evidence</a> · <a href="loads.csv">Load data</a>']
    for workload in dict.fromkeys(r["workload"] for r in rows):
        group = [r for r in rows if r["workload"] == workload]
        keys = ["load_id", "target", "gpu_count", "clients", "issued", "completed", "status", "on_time"]
        if workload == "llm_sessions":
            keys += ["recorded", "ttft_p95_s", "tpot_p95_ms", "tpot_ms", "on_time_per_min", "worst_pass", "worst_issued", "output_tok_s",
                     "gpu_seconds", "usd_per_1000_on_time", "selected_for"]
        else:
            keys += ["planned", "timing", "p95_s", "rate", "unit", "wer", "region_cer"]
        keys = [k for k in keys if any(row.get(k) is not None for row in group)]
        labels = {"ttft_p95_s": "p95 first token (s)", "tpot_p95_ms": "p95 per token (ms)",
                  "tpot_ms": "per-token limit (ms)", "output_tok_s": "output tokens/s",
                  "worst_pass": "worst client on time", "worst_issued": "worst client issued",
                  "usd_per_1000_on_time": "USD / 1,000 on time", "on_time_per_min": "on time/min"}
        headers = [labels.get(k, k.replace("_", " ")) for k in keys]
        markdown += [f"## {workload}", "", "| "+" | ".join(headers)+" |", "|"+"---|"*len(keys)]
        html += [f"<h2>{workload}</h2><div><table><thead><tr>",
                 "".join(f"<th>{h}</th>" for h in headers), "</tr></thead><tbody>"]
        for row in group:
            values = [display(row.get(k)) for k in keys]
            markdown.append("| "+" | ".join(escape(v).replace("|", "&#124;") for v in values)+" |")
            html.append("<tr>"+"".join(f"<td>{escape(v)}</td>" for v in values)+"</tr>")
        html.append("</tbody></table></div>")
        markdown.append("")
        for row in group:
            if row.get("client_details"):
                details = json.dumps(row["client_details"], indent=2)
                html.append(f'<details><summary>Clients for {escape(row["load_id"])}</summary><pre>{escape(details)}</pre></details>')
    (output/"report.md").write_text("\n".join(markdown))
    (output/"report.html").write_text("\n".join(html)+"</html>\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--tpot-ms", type=float, help="override only the tutoring time per token")
    parser.add_argument("--usd-per-gpu-hour", type=float)
    parser.add_argument("--ledger", type=Path, help="list faults for these workloads from the matching trial CSV")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for value in (args.tpot_ms, args.usd_per_gpu_hour):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error("specify finite nonnegative values")
    try:
        study = collect(args.results, args.usd_per_gpu_hour, args.tpot_ms, args.ledger)
        publish(study, args.out)
    except (ValueError, OSError, KeyError) as e:
        parser.error(str(e))
    print(args.out/"report.html")


if __name__ == "__main__":
    main()
