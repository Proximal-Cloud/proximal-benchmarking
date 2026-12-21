"""Score saved loads into a new study directory. Source files are read only."""
import argparse
import math
from pathlib import Path

from reporting.study import collect, publish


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
