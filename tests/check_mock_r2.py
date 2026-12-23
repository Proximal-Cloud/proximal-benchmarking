"""Exercise the installed Wrangler runtime. Run after npm ci and the web build."""

import json
import os
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bench.core.config import ROOT
from bench.publish import catalog, mock
from bench.publish.__main__ import initialize_mock
from bench.publish.contract import (
    check_index,
    encode,
    enqueue,
    identifier,
    read_json,
    summarize,
    validate,
)
from bench.publish.export import export_run
from bench.publish.storage import R2, Conflict, Directory


class CloudflareStack(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.home = self.work / "mock-r2"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.enterContext(mock.simulator(self.home, port))
        self.store = R2(mock.BUCKET, mock=mock.session(self.home))
        self.original = read_json(
            (ROOT / "contracts/examples/all-domains.json").read_bytes()
        )
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def cli(self, *args, blocked=None):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "bench.publish",
                "--mock-r2",
                "--home",
                str(self.work),
                *args,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if blocked:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(blocked, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def read(self, path="/api/v1/runs", status=200, method="GET"):
        try:
            res = self.http.open(
                urllib.request.Request(self.base + path, method=method), timeout=10
            )
        except urllib.error.HTTPError as exc:
            res = exc
        with res:
            self.assertEqual(res.status, status)
            if status != 200 or path == "/":
                return res.read()
            body = read_json(res.read())
            reads = int(res.headers["X-Mock-R2-Reads"])
            if "/runs/" in path:
                self.assertEqual(reads, 3)
                return validate(body)
            self.assertEqual(reads, 2 if body["count"] else 1)
            return check_index("response", body)

    def test_first_launch(self):
        initialize_mock(self.home)
        initial = self.read()
        self.assertEqual(initial["count"], 326)
        initialize_mock(self.home)
        self.assertEqual(self.read(), initial)

    def test_local_release(self):
        ui = self.read("/")
        self.assertIn(b'id="root"', ui)
        self.read("/_catalog/v1/current.json", 404)
        self.read("/v1/current.json", 404)
        for method in ["POST", "PUT", "PATCH", "DELETE"]:
            self.read(status=405, method=method)
        self.cli("publish", "--pending")
        self.assertEqual(self.read()["count"], 0)
        # The emulator must enforce both creation and update preconditions.
        for expected in (None, '"wrong"'):
            with self.assertRaises(Conflict):
                self.store.put(catalog.ROOT, b"{}", expected)

        ready = self.work / "ready"
        fixture = self.original
        path = enqueue(ready, fixture)
        original = path.read_bytes()
        path.write_bytes(original[:20])
        site = ["--site", "cdac", "--source", str(ready)]
        self.cli("collect", *site, blocked="invalid exports")
        self.assertEqual(self.cli("status")["contacts"]["cdac"]["rejected"], 1)
        path.write_bytes(original)
        self.cli("collect", *site)
        offline = ready.rename(self.work / "disconnected")
        budget = self.home / "budget.json"
        saved = budget.read_bytes()
        budget.write_bytes(encode(read_json(saved) | {"limit_bytes": 1}))
        self.cli("publish", "--pending", blocked="budget blocked")
        self.assertEqual(self.cli("status")["pending"], 1)
        self.assertEqual(self.read()["count"], 0)
        budget.write_bytes(saved)
        start = time.monotonic()
        first = self.cli("publish", "--pending")
        self.assertEqual(self.read()["rows"], [summarize(fixture)])
        self.assertLess(time.monotonic() - start, 60)
        url = "/api/v1/runs/" + fixture["id"]
        self.assertEqual(self.read(url), fixture)
        offline.rename(ready)
        self.assertEqual(
            self.cli("sync", *site, "--return-receipts")["generation"],
            first["generation"],
        )
        receipt = read_json((ready / ".receipts" / (path.name + ".json")).read_bytes())
        self.assertEqual(receipt["digest"], summarize(fixture)["digest"])
        self.assertEqual(receipt["target"], "simulation")
        self.assertTrue(path.is_file())

        partial = fixture | {
            "id": identifier("partial"),
            "started": "2026-01-02",
            "status": "partial",
            "reason": "failed",
            "trials": [],
        }
        enqueue(ready, partial)
        second = self.cli("sync", *site)
        self.assertEqual(self.read()["rows"][0]["id"], partial["id"])
        self.assertEqual(self.read(url), fixture)
        self.assertEqual(ui, self.read("/"))
        subprocess.run(
            ["node", "worker/check-local.js", self.base],
            cwd=ROOT / "web",
            check=True,
            timeout=30,
        )
        self.cli("restore", first["generation"])
        self.assertEqual(self.read()["count"], 1)
        self.cli("withdraw", fixture["id"])
        self.read(url, 404)
        self.cli("restore", second["generation"])
        self.read(url, 404)

        # A lost response after a successful conditional write is safe to replay.
        new = fixture | {"id": identifier("lost-response")}
        put = self.store.put

        def lose(key, blob, expected=None):
            put(key, blob, expected)
            if key == catalog.ROOT:
                raise TimeoutError

        with patch.object(self.store, "put", lose), self.assertRaises(TimeoutError):
            catalog.publish(self.store, [new], 10**7)
        root = catalog.root_at(self.store)[0]
        self.assertEqual(catalog.publish(self.store, [new], 10**7), root)
        self.assertEqual(self.read()["count"], 2)
        self.assertTrue(self.cli("verify")["verified"])
        self.cli("cleanup")
        self.cli("cleanup", "--apply")
        if folder := os.environ.get("BENCH_DEMO_RUN"):
            demo = export_run(Path(folder))
            self.assertEqual(demo["origin"], "demo")
            enqueue(ready, demo)
            self.cli("sync", *site)
            self.assertEqual(self.read("/api/v1/runs/" + demo["id"]), demo)

    def test_migration(self):
        csv = ROOT / "docs/reports/cdac-a100/data/cdac-tuning.csv"
        for attempt in range(2):
            result = self.cli("import-ledger", str(csv))
            self.assertEqual(
                (result["runs"], result["loads"], result["excluded"]), (130, 146, 0)
            )
            publication = self.cli("publish", "--pending")
            items = list(self.store.items())
            if not attempt:
                prior = items
                print("Pilot", publication, "bytes", sum(s for _, s, _ in items))
            else:
                self.assertEqual(items, prior)
                self.assertEqual(publication["requests"]["class_a"], 0)
        rows = []
        page = self.read()
        while True:
            rows.extend(page["rows"])
            if not page["older"]:
                break
            page = self.read("/api/v1/runs?cursor=" + page["older"])
        self.assertEqual(len({row["id"] for row in rows}), 130)
        for row in rows:
            self.assertEqual(summarize(self.read("/api/v1/runs/" + row["id"])), row)
        self.assertEqual(
            len(list((self.home / "sources" / "cdac-tuning").glob("*.json"))), 1
        )
        archive = self.work / "backup"
        self.cli("snapshot", str(archive))
        recovered = Directory(self.work / "recovered")
        copied = catalog.seed(Directory(archive), recovered, 10**7)
        self.assertEqual(copied, catalog.root_at(self.store)[0])
        catalog.verify(recovered, copied)
