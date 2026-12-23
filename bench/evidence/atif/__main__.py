"""Export a sanitized agent ledger or a benchmark result after measurement."""

import argparse
import json
from pathlib import Path

from . import export
from .mapping import export_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--result", action="store_true", help="read a saved benchmark result")
    parser.add_argument("--out", type=Path, required=True, help="new trace directory")
    args = parser.parse_args()
    data = json.loads(args.source.read_text())
    if args.result:
        print(export_result(args.source, data, args.out))
    else:
        print(export(data, args.out))


if __name__ == "__main__":
    main()
