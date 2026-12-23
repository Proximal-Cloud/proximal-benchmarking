"""The only format allowed to leave a site."""

import gzip
import hashlib
import io
import json
import os
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

from jsonschema import Draft7Validator

from bench.core.config import ROOT

SCHEMA = json.loads((ROOT / "contracts/run.schema.json").read_text())
VALIDATOR = Draft7Validator(SCHEMA)
CATALOG = json.loads((ROOT / "contracts/catalog.schema.json").read_text())
INDEXES = {
    kind: Draft7Validator({**CATALOG, "$ref": f"#/definitions/{kind}"})
    for kind in ("root", "page", "lookup", "response")
}
LIMIT = 256 * 1024
DECODED = 2 * 1024 * 1024
DOMAINS = SCHEMA["definitions"]["domain"]["enum"]
MACHINES = SCHEMA["properties"]["machine"]["enum"]


def utc(seconds=None):
    dt = datetime.now(UTC) if seconds is None else datetime.fromtimestamp(seconds, UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def encode(data):
    return json.dumps(
        data, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identifier(source):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "proximal:benchmark:" + source))


def unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("duplicate key")
    return data


def read_json(data):
    return json.loads(data, object_pairs_hook=unique)


def check_index(kind, data):
    error = next(INDEXES[kind].iter_errors(data), None)
    if error:
        raise ValueError(f"invalid {kind} at {error.json_path}: {error.validator}")
    return data


def validate(doc):
    error = next(VALIDATOR.iter_errors(doc), None)
    if error:
        raise ValueError(f"invalid run field at {error.json_path}: {error.validator}")
    if doc["started"]:
        datetime.fromisoformat(doc["started"])
    seen = set()
    for t in doc["trials"]:
        if t["id"] in seen or str(uuid.UUID(t["id"])) != t["id"]:
            raise ValueError("invalid or duplicate trial")
        seen.add(t["id"])
        if t["selected"] is not None and t["selected"] >= len(t["loads"]):
            raise ValueError("invalid selected load")
        for row in t["loads"]:
            if (
                row.get("issued") is not None
                and (row.get("completed") or 0) + (row.get("failed") or 0)
                > row["issued"]
            ):
                raise ValueError("invalid counts")
    if doc["status"] == "done" and (
        not seen
        or set(doc["requested"]) - {t["domain"] for t in doc["trials"] if t["loads"]}
    ):
        raise ValueError("missing completed domain")
    if len(encode(doc)) > DECODED:
        raise ValueError("run too large")
    return doc


def pack(doc):
    blob = gzip.compress(encode(validate(doc)), compresslevel=6, mtime=0)
    if len(blob) > LIMIT:
        raise ValueError("compressed run exceeds 256 KiB")
    return blob


def unpack(blob):
    if len(blob) > LIMIT:
        raise ValueError("oversize file")
    with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
        raw = stream.read(DECODED + 1)
    if len(raw) > DECODED:
        raise ValueError("oversize payload")
    return validate(read_json(raw))


def atomic(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def enqueue(folder, doc):
    blob = pack(doc)
    path = folder / f"{doc['id']}.{digest(blob)}.json.gz"
    if not path.exists():
        atomic(path, blob)
    return path


def read_export(path: Path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("unsafe or oversized file")
    blob = path.read_bytes()
    doc = unpack(blob)
    if path.name != f"{doc['id']}.{digest(blob)}.json.gz":
        raise ValueError("export checksum mismatch")
    return doc


def summarize(doc):
    windows = [row for t in doc["trials"] for row in t["loads"]]
    seconds = sum(
        r["seconds"] * r["gpus"]
        for r in windows
        if r["seconds"] is not None and r["gpus"]
    )
    full = (
        bool(windows)
        and doc["status"] != "partial"
        and all(r["seconds"] is not None and r["gpus"] for r in windows)
    )
    return {
        k: doc[k]
        for k in ("id", "machine", "started", "origin", "status", "requested", "price")
    } | {
        "gpu_seconds": seconds if full else None,
        "cost": seconds * doc["price"] / 3600
        if full and doc["price"] is not None
        else None,
        "digest": digest(encode(doc)),
    }
