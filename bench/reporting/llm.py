"""Render public and full-context trial JSON files into a single Markdown table and CSV."""

import argparse
import csv
import json
import re
from pathlib import Path


def write_tables(output, rows):
    """Both formats render the same records. Empty fields mean unavailable."""
    output = Path(output)
    if output.suffix not in ("", ".json"):
        output = Path(str(output) + ".json")
    fields = list(rows[0]) if rows else ["Outcome"]
    with output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def line(values):
        cells = [str(v).replace("|", r"\|").replace("\n", " ") if v is not None else "—" for v in values]
        return "| " + " | ".join(cells) + " |"

    lines = [line(fields), line(["---"] * len(fields))]
    lines.extend(line(row.values()) for row in rows)
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")


def report_rows(data):
    rows = []
    levels = list(data["levels"])
    recorded = {(level.get("context"), level["concurrency"]) for level in levels}
    for measure in data.get("measurements", []):
        match = re.fullmatch(r"(?:context (\d+) )?concurrency (\d+)", measure["name"])
        if not match:
            continue
        context = int(match[1]) if match[1] else None
        users = int(match[2])
        if (context, users) not in recorded:
            levels.append(
                {
                    "concurrency": users,
                    "context": context,
                    "completed": measure.get("completed"),
                    "num_prompts": measure.get("planned"),
                    "stop_reason": measure["stop_reason"],
                    "active_at_last_sample": measure.get("active_at_last_sample"),
                    "queued_at_last_sample": measure.get("queued_at_last_sample"),
                    "completion_status": measure["status"],
                }
            )
    for level in levels:
        rows.append(
            {
                "Model": data["target"]["model"],
                "Workload": data["dataset"],
                "Seed": data.get("seed"),
                "Trial": data.get("run", {}).get("id"),
                "Sample": "single burst" if data["bench"] == "full-context" else "single trial",
                "Server limit": level.get("server_limit"),
                "Target tokens/user": level.get("context"),
                "Users": level["concurrency"],
                "Peak decode overlap": level.get("verified_decode_concurrency"),
                "Completed": level["completed"],
                "Planned": level["num_prompts"],
                "Mean input tokens": level["total_input_tokens"] / level["completed"]
                if level["completed"] and level.get("total_input_tokens") is not None
                else None,
                "Mean output tokens": level["total_output_tokens"] / level["completed"]
                if level["completed"] and level.get("total_output_tokens") is not None
                else None,
                "Failed": level.get("failed"),
                "Interrupted": level.get("interrupted"),
                "Last server active": level.get("active_at_last_sample"),
                "Last server queued": level.get("queued_at_last_sample"),
                "Stop reason": level.get("stop_reason"),
                "Preemptions": level.get("preemptions"),
                "Simultaneous decode s": level.get("simultaneous_decode_s"),
                "Completion": level.get("completion_status"),
                "Capacity": level.get("capacity_status"),
                "Joint latency": level.get("latency_status"),
                "Joint pass fraction": level.get("joint_fraction"),
                "Output tok/s": level.get("output_throughput"),
                "p95 TTFT ms": level.get("ttft_ms", {}).get("p95"),
                "p95 TPOT ms": level.get("tpot_ms", {}).get("p95"),
                "p95 ITL ms": level.get("itl_ms", {}).get("p95"),
                "p95 E2E ms": level.get("e2el_ms", {}).get("p95"),
                "Retrieval": level.get("retrieval_status"),
                **{
                    k: data.get("serving", {}).get(k)
                    for k in ("weights", "activations", "kv_cache", "device_ids")
                },
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path, help="output filename stem")
    args = parser.parse_args()
    rows = []
    seen = set()
    for source in args.results:
        data = json.loads(source.read_text())
        if data.get("bench") not in {"standard", "full-context"}:
            parser.error(f"{source}: expected a public or full-context LLM benchmark")
        trial = data.get("run", {}).get("id") or str(source.resolve())
        if trial in seen:
            continue
        seen.add(trial)
        rows.extend(report_rows(data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_tables(args.out, rows)


if __name__ == "__main__":
    main()
