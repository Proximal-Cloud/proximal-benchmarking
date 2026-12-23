"""Run a disposable, loopback-only Wrangler configuration for the local R2 simulator."""

import fcntl
import os
import secrets
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.core.config import ROOT

from .contract import atomic, encode, read_json

BUCKET = "bench-mock"


def session(home):
    path = home / "session.json"
    if not path.exists():
        raise ValueError("start the local Worker with --mock-r2 serve first")
    return read_json(path.read_bytes())


def wait_ready(proc, port):
    for _ in range(200):
        if proc.poll() is not None:
            raise RuntimeError("Wrangler stopped before the local Worker was ready")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError("Wrangler startup timed out")


@contextmanager
def simulator(home, port):
    if not 1024 <= port <= 65535:
        raise ValueError("invalid local port")
    home = home.resolve()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
    web = ROOT / "web"
    wrangler = web / "node_modules/.bin/wrangler"
    if not wrangler.exists() or not (web / "dist/index.html").exists():
        raise ValueError("run npm ci and npm run build in web first")
    with (home / "server.lock").open("a") as lock, TemporaryDirectory() as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        creds = {
            "access_key_id": secrets.token_hex(16),
            "secret_access_key": secrets.token_hex(32),
        }
        config = {
            "name": "local-benchmark-preview",
            "main": str(web / "worker/mock.js"),
            "compatibility_date": "2026-09-01",
            "workers_dev": False,
            "preview_urls": False,
            "assets": {
                "directory": str(web / "dist"),
                "binding": "ASSETS",
                "run_worker_first": True,
            },
            "r2_buckets": [
                {
                    "binding": "LOCAL_BUCKET",
                    "bucket_name": BUCKET,
                    "local_dev": {
                        "experimental_s3_credentials": {
                            "accessKeyId": creds["access_key_id"],
                            "secretAccessKey": creds["secret_access_key"],
                        }
                    },
                }
            ],
        }
        path = Path(tmp) / "wrangler.json"
        atomic(path, encode(config))
        budget = home / "budget.json"
        if not budget.exists():
            atomic(
                budget,
                encode(
                    {
                        "bucket": BUCKET,
                        "limit_bytes": 8_000_000_000,
                        "other_reserved_bytes": 0,
                        "operations_fraction": 0,
                        "checked_at": time.time(),
                    }
                ),
            )
        cmd = [
            str(wrangler),
            "dev",
            "--config",
            str(path),
            "--local",
            "--ip",
            "127.0.0.1",
            "--port",
            str(port),
            "--persist-to",
            str(home / "state"),
            "--inspector-port",
            "0",
            "--show-interactive-dev-session=false",
        ]
        env = {
            k: os.environ[k]
            for k in ("HOME", "PATH", "TMPDIR", "USER")
            if k in os.environ
        }
        env.update(WRANGLER_HIDE_BANNER="true", WRANGLER_SEND_METRICS="false")
        with subprocess.Popen(cmd, cwd=tmp, env=env) as proc:
            try:
                wait_ready(proc, port)
                atomic(home / "session.json", encode({"port": port, **creds}))
                yield proc
            finally:
                (home / "session.json").unlink(missing_ok=True)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()


def serve(home, port, initialize):
    with simulator(home, port) as proc:
        try:
            if initialize:
                initialize()
            print(
                f"Local dashboard ready at http://127.0.0.1:{port}/#/results",
                flush=True,
            )
            raise SystemExit(proc.wait())
        except KeyboardInterrupt:
            return
