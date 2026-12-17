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

RESULTS = Path(os.environ.get("BENCH_RESULTS", ROOT / "results"))     # run folders, same as scripts/run_all.sh
DB_PATH = Path(os.environ.get("BENCH_DB", RESULTS / "bench.sqlite"))  # run index, users, settings
PLANS = Path(os.environ.get("BENCH_PLANS", ROOT / "plans"))           # saved run plans (YAML)

# Accounts whose email ends in one of these domains may start runs and see the
# research-only datasets without an explicit grant. Comma list; empty = nobody
# gets it automatically and an admin grants it per user.
EMPLOYEE_DOMAINS = [d.strip().lower().lstrip("@") for d in os.environ.get("BENCH_EMPLOYEE_DOMAINS", "").split(",") if d.strip()]
SESSION_HOURS = float(os.environ.get("BENCH_SESSION_HOURS", "12"))
COOKIE_SECURE = os.environ.get("BENCH_COOKIE_SECURE", "0") == "1"    # set 1 when served over HTTPS

# One app drives one server (which may have several GPUs). Runs started from the app
# are priced as this machine: BENCH_MACHINE, else the spec.yaml `machines:` entry whose
# `hosts` match this hostname, else `default_machine`.
MACHINE = os.environ.get("BENCH_MACHINE", "").strip() or None

# Google sign-in (optional). Set all three to show "Sign in with Google". New accounts are
# created only for Google Workspace domains in BENCH_GOOGLE_DOMAINS (default: the
# employee domains); anyone else needs an account an admin made first.
GOOGLE_CLIENT_ID = os.environ.get("BENCH_GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.environ.get("BENCH_GOOGLE_CLIENT_SECRET", "").strip()
PUBLIC_URL = os.environ.get("BENCH_PUBLIC_URL", "").strip().rstrip("/")    # e.g. https://bench.example.com
GOOGLE_DOMAINS = [d.strip().lower().lstrip("@") for d in os.environ.get("BENCH_GOOGLE_DOMAINS", "").split(",") if d.strip()] \
    or EMPLOYEE_DOMAINS


def script_env() -> dict:
    """Environment for child processes: what `source scripts/env.sh` would export."""
    env = dict(os.environ)
    env.update({"DATA_ROOT": str(DATA_ROOT), "TF_HOME": str(TF_HOME), "HF_HOME": str(HF_HOME),
                "VENVS": str(VENVS), "INPUTS": str(INPUTS), "PYTHONUNBUFFERED": "1"})
    return env
