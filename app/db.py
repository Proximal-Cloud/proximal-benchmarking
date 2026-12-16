"""SQLite: the run index, users, sessions and machine prices set in the app.
Results themselves stay in the run folders; this only indexes them. It is the app's own
bookkeeping file: nothing outside the app reads it."""
from __future__ import annotations

import json
import sqlite3
import threading
import time

from . import config

_lock = threading.RLock()
_connection: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY,
  email TEXT UNIQUE NOT NULL,
  name TEXT,
  pw_hash TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'user',          -- admin | user
  can_run INTEGER,                            -- 1 / 0 = set by an admin; NULL = by email domain
  can_view_datasets INTEGER,                  -- same
  active INTEGER NOT NULL DEFAULT 1,
  created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  user_id INTEGER NOT NULL,
  expires REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL DEFAULT 'benchmark',     -- benchmark | setup
  name TEXT,
  status TEXT NOT NULL,                       -- queued | running | done | partial | failed | cancelled
  source TEXT NOT NULL DEFAULT 'app',         -- app | cli (a run folder made on the command line) | nightly (scripts/nightly.sh)
  machine TEXT,
  tier INTEGER,
  mode TEXT,
  engine TEXT,
  plan TEXT,
  gpus TEXT,
  dir TEXT NOT NULL,
  user TEXT,
  pid INTEGER,
  created TEXT NOT NULL,
  started TEXT,
  ended TEXT,
  summary TEXT,
  is_baseline INTEGER NOT NULL DEFAULT 0,
  note TEXT
);
CREATE TABLE IF NOT EXISTS machines (
  key TEXT PRIMARY KEY,
  label TEXT,
  usd_per_gpu_hour REAL NOT NULL,
  updated TEXT
);
"""


def connect() -> sqlite3.Connection:
    """Open the app's SQLite file on first use (creating the tables), then reuse that one connection."""
    global _connection
    with _lock:
        if _connection is None:
            config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            _connection = sqlite3.connect(config.DB_PATH, check_same_thread=False, isolation_level=None)
            _connection.row_factory = sqlite3.Row
            _connection.execute("PRAGMA journal_mode=WAL")
            _connection.executescript(SCHEMA)
        return _connection


def query(sql: str, args=()) -> list[dict]:
    """Run a SELECT and return every row as a dict."""
    with _lock:
        return [dict(row) for row in connect().execute(sql, args).fetchall()]


def query_one(sql: str, args=()) -> dict | None:
    """Run a SELECT and return its first row as a dict, or None when nothing matches."""
    rows = query(sql, args)
    return rows[0] if rows else None


def execute(sql: str, args=()) -> int:
    """Run an INSERT, UPDATE or DELETE and return how many rows it changed."""
    with _lock:
        return connect().execute(sql, args).rowcount


def timestamp_now() -> str:
    """The current local time as text, in the format the tables store (YYYY-MM-DD HH:MM:SS)."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def decode_run_row(row: dict | None) -> dict | None:
    """A `runs` row as the API returns it: the JSON columns decoded and is_baseline as a bool."""
    if row is None:
        return None
    for column in ("plan", "summary", "gpus"):
        row[column] = json.loads(row[column]) if row.get(column) else None
    row["is_baseline"] = bool(row["is_baseline"])
    return row
