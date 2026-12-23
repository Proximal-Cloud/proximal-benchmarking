"""Publish immutable content first. A single conditional root write commits a batch."""

import random
import re
import sys
import time
import uuid
from collections import defaultdict

from .contract import (
    atomic,
    check_index,
    digest,
    encode,
    pack,
    read_json,
    summarize,
    unpack,
    utc,
)
from .storage import Conflict

ROOT = "v1/current.json"
MAX_INDEX = 128 * 1024
HEX = re.compile("[a-f0-9]{64}")


def key(kind, hash_):
    if not HEX.fullmatch(hash_):
        raise ValueError("invalid digest")
    return f"v1/{kind}/{hash_}.json" + (".gz" if kind == "details" else "")


def fetch(store, kind, sha):
    data, _ = store.get(key(kind, sha))
    if not data:
        raise ValueError(f"missing {kind} object")
    if kind == "details":
        doc = unpack(data)
    else:
        if len(data) > MAX_INDEX:
            raise ValueError("oversize index")
        doc = check_index("page" if kind == "pages" else kind, read_json(data))
    if digest(encode(doc)) != sha:
        raise ValueError("catalog checksum mismatch")
    return doc


def root_at(store):
    blob, etag = store.get(ROOT)
    if blob is not None and len(blob) > MAX_INDEX:
        raise ValueError("oversize catalog")
    root = check_index("root", read_json(blob)) if blob is not None else None
    return root, etag


def rows_at(store, root):
    if not root:
        return {}
    result = {}
    for page in root["pages"]:
        rows = fetch(store, "pages", page["digest"])
        if len(rows) != page["count"]:
            raise ValueError("incorrect page length")
        for row in rows:
            if row["id"] in result:
                raise ValueError("duplicate catalog row")
            result[row["id"]] = row
    if len(result) != root["count"]:
        raise ValueError("incorrect catalog length")
    ordering = [(r["started"] or "", r["id"]) for r in result.values()]
    if ordering != sorted(ordering, reverse=True):
        raise ValueError("catalog order mismatch")
    return result


def build(rows, blocked):
    pending = {}

    def index(kind, obj):
        data = encode(obj)
        if len(data) > MAX_INDEX:
            raise ValueError("index exceeded 128 KiB")
        sha = digest(data)
        pending[key(kind, sha)] = data
        return sha

    ordered = sorted(
        rows.values(), key=lambda r: (r["started"] or "", r["id"]), reverse=True
    )
    # Align full pages to the oldest records. Appends only rewrite the leading page.
    pages = []
    for end in range(len(ordered), 0, -100):
        group = ordered[max(0, end - 100) : end]
        pages.append({"count": len(group), "digest": index("pages", group)})
    parts = defaultdict(dict)
    for rid, row in rows.items():
        parts[rid[:2]][rid] = row["digest"]
    root = {
        "schema": 1,
        "generation": uuid.uuid4().hex,
        "published": utc(),
        "count": len(rows),
        "pages": pages[::-1],
        "lookup": {k: index("lookup", v) for k, v in parts.items()},
        "withdrawn": sorted(blocked),
    }
    if len(encode(root)) > MAX_INDEX:
        raise ValueError("catalog root too large")
    return check_index("root", root), pending


def verify(store, root):
    if not root or root.get("schema") != 1:
        raise ValueError("missing catalog or unknown schema")
    check_index("root", root)
    expected = {key("pages", p["digest"]) for p in root["pages"]}
    rows = rows_at(store, root)
    lookup = {}
    for prefix, h in root["lookup"].items():
        part = fetch(store, "lookup", h)
        if any(k[:2] != prefix for k in part):
            raise ValueError("wrong lookup partition")
        lookup.update(part)
        expected.add(key("lookup", h))
    if set(lookup) != set(rows) or set(rows).intersection(root["withdrawn"]):
        raise ValueError("invalid lookup membership")
    for rid, h in lookup.items():
        doc = fetch(store, "details", h)
        if summarize(doc) != rows[rid]:
            raise ValueError("run summary mismatch")
        expected.add(key("details", h))
    return expected


def budget_sizes(store, changes, limit, backfill=False):
    sizes = {k: s for k, s, _ in store.items()}
    # Allow for metadata and replacement writes. Never credit future deletions.
    total = sum(sizes.values()) + len(sizes) * 1024
    projected = total + sum(
        v + 1024 for k, v in changes.items() if k not in sizes or k == ROOT
    )
    if (
        not 0 < limit <= 8_000_000_000
        or projected > limit
        or (backfill and projected >= limit * 0.85)
    ):
        raise ValueError(f"budget blocked: {projected} projected bytes, limit {limit}")
    if projected >= limit * 0.7:
        print(f"WARNING: {projected} projected bytes of {limit}", file=sys.stderr)
    store.forecast = {
        "current_bytes": total,
        "projected_bytes": projected,
        "limit_bytes": limit,
    }
    return sizes


def publish(
    store, docs, limit, *, expected=None, withdraw=None, restore=None, preview=False
):
    for attempt in range(4):
        try:
            return commit(store, docs, limit, expected, withdraw, restore, preview)
        except Conflict:
            if attempt == 3:
                raise
            time.sleep(1 + random.random() * 2**attempt)


def seed(source, target, limit, preview=False):
    """Copy one verified local release to an empty target, including withdrawals."""
    root, _ = root_at(source)
    objects = verify(source, root)
    if any(r["origin"] == "demo" for r in rows_at(source, root).values()):
        raise ValueError("cannot seed a demo catalog")
    current, _ = root_at(target)
    if current:
        if current != root:
            raise ValueError("destination already has a different catalog")
        verify(target, current)
        return root
    sizes = {k: s for k, s, _ in source.items() if k in objects}
    sizes[ROOT] = len(encode(root))
    existing = budget_sizes(target, sizes, limit, backfill=True)
    if not preview:
        for name in sorted(objects):
            if name not in existing:
                data, _ = source.get(name)
                if data is None:
                    raise ValueError("source changed during migration")
                target.put(name, data)
        verify(target, root)
        target.put(ROOT, encode(root))
        if root_at(target)[0] != root:
            raise Conflict(ROOT)
    return root


def commit(store, docs, limit, expected, withdraw, restore, preview):
    old, etag = root_at(store)
    rows = rows_at(store, old)
    blocked = set((old or {}).get("withdrawn", []))
    pending = {}
    updates = {}
    if restore:
        if not re.fullmatch("[a-f0-9]{32}", restore):
            raise ValueError("invalid generation")
        backup = read_json(store.get(f"rollback/{restore}.json")[0] or b"{}")
        verify(store, backup)
        blocked.update(backup["withdrawn"])
        rows = {i: r for i, r in rows_at(store, backup).items() if i not in blocked}
    if withdraw:
        if withdraw not in rows:
            raise ValueError("unknown run")
        del rows[withdraw]
        blocked.add(withdraw)
    for doc in docs:
        if store.remote and doc["origin"] == "demo":
            raise ValueError("demo data cannot enter R2")
        blob = pack(doc)
        row = summarize(doc)
        rid, h = row["id"], row["digest"]
        if rid in blocked:
            raise ValueError("withdrawn run")
        prior = rows.get(rid, {}).get("digest")
        if prior == h:
            if fetch(store, "details", h) != doc:
                raise ValueError("unverified duplicate")
            continue
        if prior and (prior != expected or len(docs) != 1):
            raise ValueError(f"conflicting revision for {rid}, expected {prior}")
        rows[rid] = updates[rid] = row
        pending[key("details", h)] = blob
    if old and not (updates or restore or withdraw):
        return old
    root, indexes = build(rows, blocked)
    pending.update(indexes)
    if old:
        pending[f"rollback/{old['generation']}.json"] = encode(old)
    sizes = budget_sizes(
        store,
        {k: len(v) for k, v in pending.items()} | {ROOT: len(encode(root))},
        limit,
        any(d["origin"] == "legacy" for d in docs),
    )
    if preview:
        return root
    for name, blob in pending.items():
        if name not in sizes:
            store.put(name, blob)
        else:
            if name.startswith("v1/details/"):
                fetch(store, "details", name.split("/")[-1].split(".")[0])
                continue
        if store.get(name)[0] != blob:
            raise ValueError("failed object read-back")
    store.put(ROOT, encode(root), etag)
    current, _ = root_at(store)
    if current != root:
        raise Conflict(ROOT)
    return root


def cleanup(store, journal, apply=False, now=None):
    now = time.time() if now is None else now
    current, etag = root_at(store)
    keep = verify(store, current)
    items = list(store.items())
    expired = set()
    for name, _, modified in items:
        if re.fullmatch(r"rollback/[a-f0-9]{32}\.json", name):
            if now - modified >= 30 * 86400:
                expired.add(name)
            else:
                keep.update(verify(store, read_json(store.get(name)[0])))
    pattern = (
        r"v1/(?:(?:pages|lookup)/[0-9a-f]{64}\.json|details/[0-9a-f]{64}\.json\.gz)"
    )
    candidates = {
        name: size
        for name, size, modified in items
        if name in expired
        or (
            re.fullmatch(pattern, name)
            and name not in keep
            and now - modified >= 7 * 86400
        )
    }
    previous = read_json(journal.read_bytes()) if journal.exists() else {}
    if apply:
        if (
            previous.get("generation") != current["generation"]
            or candidates != previous["objects"]
        ):
            raise ValueError("run cleanup preview again before deletion")
        if root_at(store)[1] != etag:
            raise Conflict(ROOT)
        for name in sorted(candidates):
            store.delete(name)
        verify(store, current)
    atomic(
        journal,
        encode(
            {
                "generation": current["generation"],
                "objects": {} if apply else candidates,
            }
        ),
    )
    by_prefix = {}
    for name, size in candidates.items():
        prefix = name.rsplit("/", 1)[0]
        by_prefix[prefix] = by_prefix.get(prefix, 0) + size
    return {
        "objects": len(candidates),
        "bytes": sum(candidates.values()),
        "bytes_by_prefix": by_prefix,
        "deleted": apply,
    }
