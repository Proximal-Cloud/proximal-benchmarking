"""Rebuild both B70 tutoring studies from the original trial tree or extracted audit."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/reports/intel-b70/data/intel-serving.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="directory containing trial-NNN-llm")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--usd-per-gpu-hour", type=float)
    args = parser.parse_args()
    with LEDGER.open(newline="") as stream:
        loads = [r for r in csv.DictReader(stream) if r["workload"] == "llm" and r["outcome"] == "done"]
    files = [args.archive.resolve() / f"trial-{int(r['trial']):03d}-llm" / (r["clients_or_workers"] + ".json") for r in loads]
    for path, row in zip(files, loads):
        result = json.loads(path.read_text())
        level, = result["levels"]
        if (level["concurrency"] != int(row["clients_or_workers"])
                or len(level["requests"]) != int(row["issued"])
                or level["measurement"]["completed"] != int(row["completed"])):
            parser.error(f"{path} does not match the published trial")
    args.out.mkdir(parents=True, exist_ok=False)
    price = [] if args.usd_per_gpu_hour is None else ["--usd-per-gpu-hour", str(args.usd_per_gpu_hour)]
    for limit in ("60", "80"):
        output = args.out.resolve() / limit
        subprocess.run([sys.executable, "-m", "bench.reporting.study", *files, "--ledger", LEDGER,
                        "--out", output, "--tpot-ms", limit, *price], check=True, cwd=ROOT)
        study = json.loads((output / "manifest.json").read_text())
        rows = study["rows"]
        passed = [r for r in rows if r["status"] == "qualified"]
        missed = sum(r["worst_pass"] == 0 for r in passed)
        print(limit, "ms", study["study_id"], sum(r["issued"] for r in rows), "turns",
              len(passed), "passing loads,", missed, "with a client missing every turn", flush=True)


if __name__ == "__main__":
    main()
