import gzip
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bench.core.config import ROOT
from bench.publish import catalog, contract
from bench.publish.__main__ import allocation, collect, snapshot
from bench.publish.export import begin, export_run, finish
from bench.publish.legacy import ledger
from bench.publish.storage import Conflict, Directory


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.store = Directory(self.home / "catalog")
        self.run = self.home / "run"
        self.run.mkdir()
        begin(self.run, "cdac", ["asr"])
        self.write(
            "report",
            {
                "pricing": {"machine": "cdac", "usd_per_gpu_hour": 0.2},
                "selected_loads": {"asr.json": 0},
            },
        )
        self.write(
            "asr",
            {
                "bench": "asr",
                "latency_batch1_s": {"p95": 1},
                "wer": 0,
                "measurements": [{"duration_s": 2}, {"duration_s": 10}],
                "throughput": [{"batch_size": 1, "rtfx": 50}],
                "samples": [{"text": "private text"}],
                "machine": {"host": "private host"},
            },
        )
        with patch.dict("os.environ", BENCH_OUTBOX=str(self.home / "ready")):
            self.path = finish(self.run, "done")
        self.doc = contract.read_export(self.path)

    def write(self, name, data):
        (self.run / f"{name}.json").write_bytes(contract.encode(data))

    def publish(self, *docs, **opts):
        return catalog.publish(self.store, docs, 10**7, **opts)

    def test_projection(self):
        self.assertEqual(self.doc, export_run(self.run))
        self.assertNotIn(b"private", gzip.decompress(self.path.read_bytes()))
        trial = self.doc["trials"][0]
        self.assertEqual(trial["selected"], 1)
        self.assertEqual(trial["wer"], 0)
        self.assertEqual(contract.summarize(self.doc)["gpu_seconds"], 12)
        self.assertAlmostEqual(contract.summarize(self.doc)["cost"], 12 * 0.2 / 3600)
        with self.assertRaises(ValueError):
            contract.pack(self.doc | {"secret": "bad"})
        with self.assertRaises(ValueError):
            contract.unpack(gzip.compress(b"x" * (contract.DECODED + 1)))
        with self.assertRaises(ValueError):
            contract.read_json(b'{"id":1,"id":2}')
        self.path.write_bytes(self.path.read_bytes() + b"\0")
        with self.assertRaises(ValueError):
            contract.read_export(self.path)

    def test_collect(self):
        self.assertEqual(
            collect(self.home, "cdac", str(self.home / "ready")), {"collected": 1}
        )
        with self.assertRaises(ValueError):
            collect(self.home, "intel", str(self.home / "ready"))
        with self.assertRaises(ValueError):
            collect(self.home, "cdac", "-bad:/tmp")

    def test_repeat(self):
        self.write("run", {"plan": {"repeats": 3}})
        self.write("repeats", {"reported": "rep2"})
        for i in range(1, 4):
            d = self.run / f"rep{i}"
            d.mkdir()
            self.write(
                f"rep{i}/asr",
                {"bench": "asr", "run": {"id": str(i)}, "throughput": [{"wall_s": i}]},
            )
        doc = export_run(self.run)
        self.assertEqual(doc["reported"], 2)
        self.assertEqual(contract.summarize(doc)["gpu_seconds"], 6)

    def test_incomplete(self):
        self.write(
            "publication", {"id": self.doc["id"], "machine": "cdac", "state": "running"}
        )
        with self.assertRaises(ValueError):
            export_run(self.run)
        self.write(
            "publication",
            {
                "id": self.doc["id"],
                "machine": "cdac",
                "state": "done",
                "requested": ["ocr", "asr"],
            },
        )
        self.assertEqual(export_run(self.run)["status"], "partial")
        self.write("report", {"pricing": {"machine": "intel"}})
        with self.assertRaises(ValueError):
            export_run(self.run)

    def test_crash_duplicate_and_conflict(self):
        root = self.publish(self.doc)
        self.assertEqual(root, self.publish(self.doc))
        other = self.doc | {"id": contract.identifier("another")}
        original = self.store.put

        def stop(key, data, expected=None):
            if key == catalog.ROOT:
                raise TimeoutError
            original(key, data, expected)

        with patch.object(self.store, "put", stop), self.assertRaises(TimeoutError):
            self.publish(other)
        self.assertEqual(root, catalog.root_at(self.store)[0])
        self.assertEqual(self.publish(other)["count"], 2)
        with self.assertRaises(ValueError):
            self.publish(other | {"price": 1})
        with self.assertRaises(Conflict):
            original(catalog.ROOT, b"{}", expected="old")
        restored = self.publish(restore=root["generation"])
        self.assertEqual(restored["count"], 1)
        self.publish(withdraw=self.doc["id"])
        self.assertEqual(self.publish(restore=root["generation"])["count"], 0)
        with self.assertRaises(ValueError):
            self.publish(self.doc)

    def test_upgrade_and_verify_comparison_index(self):
        root = self.publish(self.doc)
        old = {k: v for k, v in root.items() if k != "explore"}
        self.store.put(
            catalog.ROOT, contract.encode(old), catalog.root_at(self.store)[1]
        )
        catalog.verify(self.store, old)
        upgraded = self.publish()
        self.assertEqual(upgraded["explore"], root["explore"])
        index = catalog.read_metrics(self.store, upgraded)
        trial = index[self.doc["id"]]["trials"][0]
        self.assertEqual(trial["loads"][1]["rate"], 50)
        self.assertNotIn("samples", trial)
        self.assertEqual(self.publish(withdraw=self.doc["id"])["explore"], [])
        name = catalog.key("metrics", upgraded["explore"][0])
        self.store.put(name, b"bad", self.store.get(name)[1])
        with self.assertRaisesRegex(ValueError, "corrupt comparison"):
            catalog.verify(self.store, upgraded)

    def test_budget_snapshot_and_cleanup(self):
        with self.assertRaises(ValueError):
            catalog.publish(self.store, [self.doc], 1)
        self.assertFalse(list(self.store.items()))
        root = self.publish(self.doc)
        self.assertEqual(snapshot(self.store, self.home / "snap", False)["runs"], 1)
        catalog.verify(Directory(self.home / "snap"), root)
        other = self.doc | {"origin": "demo", "id": contract.identifier("demo")}
        self.publish(other)
        with self.assertRaises(ValueError):
            snapshot(self.store, self.home / "other", False)
        self.publish(withdraw=other["id"])
        journal = self.home / "preview"
        now = time.time() + 35 * 86400
        with self.assertRaises(ValueError):
            catalog.cleanup(self.store, journal, True, now)
        self.assertGreater(
            catalog.cleanup(self.store, journal, False, now)["objects"], 0
        )
        catalog.cleanup(self.store, journal, True, now)
        self.assertEqual(catalog.cleanup(self.store, journal, False, now)["objects"], 0)
        catalog.verify(self.store, catalog.root_at(self.store)[0])

    def test_cdac_pilot(self):
        docs, skipped = ledger(ROOT / "docs/reports/cdac-a100/data/cdac-tuning.csv")
        self.assertEqual((len(docs), skipped), (130, 0))
        loads = [r for doc in docs for t in doc["trials"] for r in t["loads"]]
        self.assertEqual(len(loads), 146)
        az = next(r for r in loads if r["rate"] == 447.58277)
        self.assertEqual(
            (az["load"], az["seconds"], az["completed"]), (44, 56.859293, 1788)
        )
        self.assertAlmostEqual(az["wer"], 0.13990268)
        root = self.publish(*docs)
        self.assertEqual(len(catalog.rows_at(self.store, root)), 130)
        self.assertEqual(self.publish(*docs), root)

    def test_seed_keeps_withdrawals_and_skips_rollback(self):
        target = Directory(self.home / "copy")
        other = self.doc | {"id": contract.identifier("old")}
        self.publish(self.doc, other)
        root = self.publish(withdraw=other["id"])
        catalog.seed(self.store, target, 10**7, preview=True)
        self.assertFalse(list(target.items()))
        for _ in range(2):
            self.assertEqual(catalog.seed(self.store, target, 10**7), root)
        self.assertEqual(catalog.root_at(target)[0]["withdrawn"], [other["id"]])
        self.assertFalse(any(k.startswith("rollback/") for k, *_ in target.items()))
        self.publish(withdraw=self.doc["id"])
        with self.assertRaises(ValueError):
            catalog.seed(self.store, target, 10**7)

    def test_terminal_attempts_and_interrupted_recovery(self):
        self.write(
            "run",
            {
                "state": "running",
                "steps": [
                    {"key": "rep2/asr", "state": "cancelled", "error": "private"}
                ],
            },
        )
        self.write(
            "publication",
            {
                "id": self.doc["id"],
                "machine": "cdac",
                "state": "running",
                "requested": ["asr"],
            },
        )
        with patch.dict("os.environ", BENCH_OUTBOX=str(self.home / "ready")):
            result = contract.read_export(finish(self.run, "cancelled"))
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["reason"], "cancelled")
        self.assertEqual(
            result["attempts"],
            [
                {
                    "domain": "asr",
                    "repeat": 2,
                    "state": "cancelled",
                    "wall_seconds": None,
                }
            ],
        )
        with self.assertRaises(ValueError):
            finish(self.run, "done")
        self.write("run", {})
        (self.run / "trials.tsv").write_text(
            "asr_nemo\t100\tstarted\t-\nasr_nemo\t105\tfinished\t1\nasr_hf\t106\tstarted\t-\n"
        )
        attempts = export_run(self.run)["attempts"]
        self.assertEqual([a["state"] for a in attempts], ["failed", "interrupted"])
        self.assertEqual(attempts[0]["wall_seconds"], 5)

    def test_contract_and_production_guards(self):
        demo = contract.read_json(
            (ROOT / "contracts/examples/all-domains.json").read_bytes()
        )
        self.assertEqual(contract.summarize(contract.validate(demo))["cost"], 0.05)
        with patch.object(self.store, "remote", True), self.assertRaises(ValueError):
            self.publish(demo)
        with self.assertRaises(ValueError):
            contract.validate(
                demo
                | {
                    "trials": [
                        demo["trials"][0]
                        | {"loads": [demo["trials"][0]["loads"][0] | {"completed": 11}]}
                    ]
                }
            )
        root = self.publish(self.doc)
        with self.assertRaises(ValueError):
            catalog.verify(self.store, root | {"unsupported": "field"})
        data = {
            "checked_at": time.time(),
            "bucket": "test",
            "limit_bytes": 8_000_000_000,
            "other_reserved_bytes": 3_000_000_000,
            "operations_fraction": 0,
        }
        path = self.home / "budget.json"
        path.write_bytes(contract.encode(data))
        self.assertEqual(allocation(self.home, "test"), 5_000_000_000)
        for override in (
            {"checked_at": 0},
            {"operations_fraction": 0.85},
            {"bucket": "other"},
        ):
            path.write_bytes(contract.encode(data | override))
            with self.assertRaises(ValueError):
                allocation(self.home, "test")

    def test_conditional_publish_rebases_after_concurrent_writer(self):
        other = self.doc | {"id": contract.identifier("concurrent")}
        original = self.store.put
        raced = False

        def write(key, data, expected=None):
            nonlocal raced
            if key == catalog.ROOT and not raced:
                raced = True
                self.publish(other)
            original(key, data, expected)

        with (
            patch.object(self.store, "put", write),
            patch("bench.publish.catalog.time.sleep"),
        ):
            root = self.publish(self.doc)
        self.assertEqual(root["count"], 2)
        catalog.verify(self.store, root)
