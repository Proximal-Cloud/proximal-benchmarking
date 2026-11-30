"""SQLite: the run index and machine prices set in the app.
Results themselves stay in the run folders; this only indexes them."""
from __future__ import annotations

import json
import sqlite3
import threading
import time

from . import config

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL DEFAULT 'benchmark',   -- benchmark | setup
  name TEXT, status TEXT NOT NULL,            -- queued | running | done | partial | failed | cancelled
  source TEXT NOT NULL DEFAULT 'app',         -- app | cli (a run folder made on the command line)
  machine TEXT, tier INTEGER, mode TEXT, engine TEXT, plan TEXT, gpus TEXT, dir TEXT NOT NULL,
  user TEXT, pid INTEGER, created TEXT NOT NULL, started TEXT, ended TEXT,
  summary TEXT, is_baseline INTEGER NOT NULL DEFAULT 0, note TEXT);
CREATE TABLE IF NOT EXISTS machines (key TEXT PRIMARY KEY, label TEXT, usd_per_gpu_hour REAL NOT NULL, updated TEXT);
"""


def conn() -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            _conn = sqlite3.connect(config.DB_PATH, check_same_thread=False, isolation_level=None)
            _conn.row_factory = sqlite3.Row
            _conn.execute("PRAGMA journal_mode=WAL")
            _conn.executescript(SCHEMA)
        return _conn


def q(sql: str, args=()) -> list[dict]:
    with _lock:
        return [dict(r) for r in conn().execute(sql, args).fetchall()]


def one(sql: str, args=()) -> dict | None:
    rows = q(sql, args)
    return rows[0] if rows else None


def ex(sql: str, args=()) -> int:
    with _lock:
        return conn().execute(sql, args).rowcount


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def run_row(r: dict | None) -> dict | None:
    """Decode the JSON columns of a runs row."""
    if r is None:
        return None
    for k in ("plan", "summary", "gpus"):
        r[k] = json.loads(r[k]) if r.get(k) else None
    r["is_baseline"] = bool(r["is_baseline"])
    return r
