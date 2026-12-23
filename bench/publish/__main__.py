"""Transfer dashboard measurements without giving GPU hosts cloud credentials."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .catalog import ROOT, cleanup, publish, root_at, rows_at, seed, verify
from .contract import (
    DOMAINS,
    MACHINES,
    atomic,
    encode,
    enqueue,
    read_export,
    read_json,
    summarize,
    utc,
)
from .export import begin, export_run, finish, queue_root
from .legacy import inventory, ledger
from .storage import R2, Directory


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--home",
        type=Path,
        default=Path(os.environ.get("BENCH_PUBLISH_HOME", ".bench-publish")),
    )
    parser.add_argument(
        "--bucket", help="use the named private R2 bucket instead of a local catalog"
    )
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("begin", "finish", "export"):
        p = subs.add_parser(action)
        p.add_argument("folder", type=Path)
        if action == "begin":
            p.add_argument("--machine", required=True)
            p.add_argument("--domains", choices=DOMAINS, nargs="*", default=[])
        elif action == "finish":
            p.add_argument(
                "--state",
                choices=("done", "partial", "failed", "cancelled"),
                required=True,
            )
        else:
            p.add_argument("--machine", choices=MACHINES)
            p.add_argument("--legacy-key")
            p.add_argument("--media-gpus", type=int)
            p.add_argument("--outbox", type=Path)
    p = subs.add_parser("inventory")
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--dry-run", action="store_true")
    p = subs.add_parser("import-ledger")
    p.add_argument("path", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p = subs.add_parser("snapshot")
    p.add_argument("output", type=Path)
    p.add_argument("--allow-demo", action="store_true")
    p = subs.add_parser("seed")
    p.add_argument("source", type=Path)
    p.add_argument("--dry-run", action="store_true")
    for action in ("sync", "collect", "publish"):
        p = subs.add_parser(action)
        if action != "publish":
            p.add_argument("--site", choices=MACHINES, required=True)
            p.add_argument(
                "--source", help="ready directory or SSH alias:/absolute/path"
            )
        if action != "collect":
            p.add_argument("--dry-run", action="store_true")
            p.add_argument(
                "--expected", help="previous digest for a single corrected run"
            )
        if action == "publish":
            p.add_argument("--pending", action="store_true")
    subs.add_parser("status")
    subs.add_parser("verify")
    subs.add_parser("cleanup").add_argument("--apply", action="store_true")
    subs.add_parser("withdraw").add_argument("id")
    subs.add_parser("restore").add_argument("generation")
    return parser.parse_args()


def collect(home, site, src):
    if not src:
        src = read_json((home / "sites.json").read_bytes())[site]
    if ":" in src:
        if (
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*:/[a-zA-Z0-9_/.-]+", src)
            or ".." in src
        ):
            raise ValueError("use a trusted SSH alias and absolute directory")
        cache = home / "collected" / site
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "rsync",
                "-rt",
                "--partial-dir=.partial",
                "--max-size=262144",
                "-e",
                "ssh -o StrictHostKeyChecking=yes",
                "--include=*.json.gz",
                "--exclude=*",
                "--",
                src.rstrip("/") + "/",
                str(cache) + "/",
            ],
            check=True,
        )
    else:
        cache = Path(src).expanduser()
    if not cache.is_dir() or cache.is_symlink():
        raise ValueError("invalid collection directory")
    count = 0
    for path in sorted(cache.glob("*.json.gz")):
        if (home / "receipts" / path.name).exists():
            continue
        doc = read_export(path)
        if doc["machine"] != site:
            raise ValueError("unexpected machine in export")
        atomic(home / "pending" / path.name, path.read_bytes())
        count += 1
    atomic(home / "contacts" / site, encode({"collected": utc(), "files": count}))
    return {"collected": count}


def snapshot(store, output, allow_demo):
    root, _ = root_at(store)
    objects = verify(store, root)
    if output.exists():
        raise ValueError("use a new snapshot directory")
    if len(objects) > 19500:
        raise ValueError("snapshot too large for free Workers assets")
    if not allow_demo and any(
        r["origin"] == "demo" for r in rows_at(store, root).values()
    ):
        raise ValueError("demo data is restricted to local testing")
    for name in sorted(objects):
        atomic(output / name, store.get(name)[0])
    atomic(output / ROOT, encode(root))
    return {
        "runs": root["count"],
        "generation": root["generation"],
        "objects": len(objects) + 1,
    }


def allocation(home, bucket):
    if not bucket:
        return 8_000_000_000
    data = read_json((home / "budget.json").read_bytes())
    if data["bucket"] != bucket or not 0 <= time.time() - data["checked_at"] <= 86400:
        raise ValueError("refresh account usage and budget before publishing")
    if not 0 <= data["operations_fraction"] < 0.85 or data["other_reserved_bytes"] < 0:
        raise ValueError("review account allowance before publishing")
    return min(data["limit_bytes"], 8_000_000_000 - data["other_reserved_bytes"])


def operation(a):
    home = a.home
    if a.action == "inventory":
        return inventory(a.root)
    if a.action == "import-ledger":
        docs, excluded = ledger(a.path)
        if not a.dry_run:
            for doc in docs:
                enqueue(home / "pending", doc)
        return {
            "runs": len(docs),
            "loads": sum(len(t["loads"]) for d in docs for t in d["trials"]),
            "excluded": excluded,
            "dry_run": a.dry_run,
        }
    if a.action in ("collect", "sync"):
        result = collect(home, a.site, a.source)
        if a.action == "collect":
            return result
    pending = sorted((home / "pending").glob("*.json.gz"))
    store = R2(a.bucket) if a.bucket else Directory(home / "catalog")
    if a.action == "status":
        root, _ = root_at(store)
        return {
            "contacts": {
                f.name: read_json(f.read_bytes()) for f in (home / "contacts").glob("*")
            },
            "pending": len(pending),
            "oldest_seconds": int(time.time() - min(p.stat().st_mtime for p in pending))
            if pending
            else None,
            "published": (root or {}).get("count", 0),
            "bytes": sum(s for _, s, _ in store.items()),
        }
    if a.action == "snapshot":
        return snapshot(store, a.output, a.allow_demo)
    if a.action == "verify":
        return {"verified": len(verify(store, root_at(store)[0]))}
    if a.action == "cleanup":
        if pending:
            raise ValueError("resolve pending batches before cleanup")
        return cleanup(store, home / "cleanup.json", a.apply)
    limit = allocation(home, a.bucket)
    if a.action == "seed":
        if pending:
            raise ValueError("resolve pending batches before migration")
        root = seed(Directory(a.source), store, limit, a.dry_run)
    elif a.action in ("restore", "withdraw"):
        if pending:
            raise ValueError("resolve pending batches first")
        if a.action == "restore":
            root = publish(store, [], limit, restore=a.generation)
        else:
            root = publish(store, [], limit, withdraw=a.id)
    else:
        docs = [read_export(f) for f in pending]
        root = publish(store, docs, limit, expected=a.expected, preview=a.dry_run)
        if not a.dry_run:
            rows = rows_at(store, root)
            for doc, path in zip(docs, pending):
                if rows[doc["id"]] != summarize(doc):
                    raise ValueError("receipt mismatch")
                enqueue(home / "backup", doc)
                atomic(
                    home / "receipts" / path.name,
                    encode({"generation": root["generation"], "at": utc()}),
                )
                path.unlink()
    return {
        "runs": root["count"],
        "generation": root["generation"],
        "dry_run": getattr(a, "dry_run", False),
    }


def main():
    os.umask(0o077)
    a = options()
    if a.action == "begin":
        begin(a.folder, a.machine, a.domains)
        return
    if a.action == "finish":
        print(finish(a.folder, a.state) or "Demo excluded from collection")
        return
    if a.action == "export":
        print(
            enqueue(
                a.outbox or queue_root(),
                export_run(a.folder, a.machine, a.legacy_key, a.media_gpus),
            )
        )
        return
    a.home.mkdir(parents=True, exist_ok=True)
    with (a.home / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = a.bucket or "local"
        if (a.home / "target").exists() and (a.home / "target").read_text() != target:
            raise ValueError("use a separate --home per bucket or local catalog")
        atomic(a.home / "target", target.encode())
        print(json.dumps(operation(a), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Publication stopped: {exc}")
