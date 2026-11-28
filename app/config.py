"""Paths and settings for the benchmark web app. Everything comes from the same
environment variables scripts/env.sh sets, so the app and the command line agree."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))   # reuse bench/common.py

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/data"))
TF_HOME = Path(os.environ.get("TF_HOME", DATA_ROOT / "tokenfactory"))
HF_HOME = Path(os.environ.get("HF_HOME", DATA_ROOT / "hf"))
VENVS = Path(os.environ.get("VENVS", TF_HOME / "venvs"))
INPUTS = Path(os.environ.get("INPUTS", TF_HOME / "bench-inputs"))

RESULTS = Path(os.environ.get("BENCH_RESULTS", ROOT / "results"))     # same folder as scripts/run_all.sh
DB_PATH = Path(os.environ.get("BENCH_DB", RESULTS / "bench.sqlite"))  # machine prices set in the app

# One app drives one server (which may have several GPUs). Results from the app are priced
# as this machine: BENCH_MACHINE, else the spec.yaml `machines:` entry whose `hosts` match
# this hostname, else `default_machine`.
MACHINE = os.environ.get("BENCH_MACHINE", "").strip() or None
