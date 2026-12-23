import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.workloads.ocr.inputs import Page, load_pages, markdown_artifacts, text_score
from bench.workloads.ocr.workers import run_level


class OcrTest(unittest.TestCase):
    def test_raw_markdown_artifacts(self):
        self.assertEqual(
            markdown_artifacts("A▁B  ____"),
            {
                "longest_symbol_run": 4,
                "repeated_symbol": "_",
                "visible_boundary_markers": 1,
            },
        )
        self.assertEqual(markdown_artifacts("text only")["longest_symbol_run"], 0)

    def test_missing_reference_block_counts_deletions(self):
        def paragraph(x, text):
            return {
                "category_type": "text_block",
                "text": text,
                "poly": [x, 0, x + 9, 0, x + 9, 9, x, 9],
            }

        refs = {
            "layout_dets": [
                paragraph(0, "one"),
                paragraph(20, "two"),
                paragraph(40, None),
            ]
        }
        pred = {"blocks": [{"bbox_xyxy": [0, 0, 9, 9], "text": "one"}]}
        score = text_score(refs, pred)
        self.assertEqual(
            (
                score["matched_regions"],
                score["reference_chars"],
                score["character_edits"],
            ),
            (1, 6, 3),
        )

    def test_layout_and_boundary_diagnostics(self):
        refs = {
            "layout_dets": [
                {
                    "category_type": "text_block",
                    "text": "a b",
                    "poly": [x, 0, x + 10, 0, x + 10, 10, x, 10],
                }
                for x in [0, 0, 20, 40]
            ]
        }
        pred = {
            "blocks": [
                {"bbox_xyxy": [0, 0, 10, 10], "text": "a▁b"},
                {"bbox_xyxy": [20, 0, 22, 10], "text": "a"},
            ]
        }
        scores = text_score(refs, pred)
        for key in (
            "matched_regions",
            "no_overlap_regions",
            "below_threshold_regions",
            "contested_regions",
        ):
            self.assertEqual(scores[key], 1, key)
        self.assertEqual(scores["unmatched_reference_chars"], 9)
        self.assertEqual(scores["character_edits"], 10)
        self.assertEqual(scores["boundary_space_character_edits"], 9)

    def test_named_snapshot_preserves_source_and_matches_original_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            items = []
            for source, name in [
                ("book", "b"),
                ("book", "c"),
                ("exam", "a"),
                ("missing", "x"),
            ]:
                items.append(
                    {
                        "page_info": {
                            "image_path": name,
                            "page_attribute": {"language": "en", "data_source": source},
                        }
                    }
                )
                if source != "missing":
                    (root / "images" / name).write_bytes(name.encode())
            (root / "OmniDocBench.json").write_text(json.dumps(items))
            pages, _, source = load_pages(None, root, 2)
            self.assertEqual([p.page_id for p in pages], ["b", "a"])
            self.assertEqual(source["available_pages"], 3)

    def test_worker_exit_and_stall_preserve_started_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "indic_ocr.py").write_text(
                "import os, time\nclass IndicOCR:\n"
                " @classmethod\n def from_pretrained(cls,*args,**kwargs): return cls()\n"
                " def parse(self,path):\n"
                "  if path=='crash': os._exit(3)\n"
                "  if path=='hang': time.sleep(20)\n"
                "  return {'markdown':'hello','blocks':[]}\n"
            )
            for name, reason in [("crash", "worker exit"), ("hang", "worker timeout")]:
                with self.subTest(name=name):
                    pages = [(0, Page("ok", "ok", "")), (1, Page(name, name, ""))]
                    rows, _, _, stop, _ = run_level(tmp, {}, pages, 1, 1.5, "warmup")
                    self.assertTrue(rows[0]["ok"])
                    self.assertIn(reason, stop)
                    self.assertFalse(rows[1]["ok"])

    def test_cli_propagates_worker_failure_after_saving_partial_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "page.png").touch()
            (root / "indic_ocr.py").write_text(
                "class IndicOCR:\n"
                "    @classmethod\n"
                "    def from_pretrained(cls, repo, **kwargs):\n"
                "        raise RuntimeError('initialization failed')\n"
            )
            output = root / "result.json"
            proc = subprocess.run(
                [sys.executable, "-m", "bench.workloads.ocr.run",
                 "--repo", tmp, "--pages-dir", tmp, "--workers", "1", "--passes", "1",
                 "--parser-kwargs", '{"device":"cpu"}', "--out", str(output)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("initialization failed", proc.stderr)
            result = json.loads(output.read_text())
            self.assertEqual(result["levels"][0]["pages"], 0)
            self.assertEqual(result["measurements"][0]["status"], "failed")

    def test_export_keeps_page_name_and_rejects_partial_pass(self):
        from bench.evidence.records import file_sha256
        from bench.workloads.ocr.export import export

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotations = root / "OmniDocBench.json"
            annotations.write_text(
                json.dumps([{"page_info": {"image_path": "test.page.png"}}])
            )
            report = {
                "source": {"annotation_sha256": file_sha256(annotations)},
                "manifest": [{"page_id": "test.page.png"}],
                "levels": [{"workers": 2, "planned": 2}],
                "artifacts": "raw",
            }
            result = root / "ocr.json"
            result.write_text(json.dumps(report))
            level = root / "raw/workers-2"
            level.mkdir(parents=True)
            (level / "0.md").write_text("Hello")
            (level / "requests.jsonl").write_text(
                json.dumps({"index": 0, "ok": True, "page_id": "test.page.png"})
            )
            export(result, root, 2, 1, root / "first")
            self.assertEqual(
                (root / "first/predictions/test.page.md").read_text(), "Hello"
            )
            with self.assertRaisesRegex(ValueError, "only 0/1"):
                export(result, root, 2, 2, root / "second")
