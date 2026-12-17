import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from bodhan_eval import asr_examples, evaluate, main, score


class BodhanDatasetsTest(unittest.TestCase):
    def test_asr_manifest_and_pooled_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                dict(id=str(i), lang="gom", source="test", audio=f"{i}.wav", text=text)
                for i, text in enumerate(["One, TWO three.", "Four"])
            ]
            (root / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
            examples = list(asr_examples(root))
            self.assertEqual(examples[0].path, root / "0.wav")
            scores = evaluate(
                "asr", examples, lambda e: "one two three" if e.id == "0" else "", root
            )
            pooled = next(r for r in scores if r["group"] == ("all",))
            self.assertEqual((pooled["wer"], pooled["empty"]), (0.25, 1))
            self.assertEqual(pooled["cer"], 4 / 17)

    @patch("bodhan_eval.predictor", return_value=lambda example: example.reference)
    def test_ocr_sampling(self, _predictor):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = []
            for subset, labels in (
                ("indicpages", "ground_truth"),
                ("iiith_hw", "text"),
            ):
                group = root / subset / "hi"
                (group / "images").mkdir(parents=True)
                (group / labels).mkdir()
                ids = []
                for i in range(5):
                    image = group / "images" / f"{i}.png"
                    image.touch()
                    (group / labels / f"{i}.txt").write_text(str(i))
                    ids.append(image.relative_to(root).as_posix())
                groups.append(
                    sorted(ids, key=lambda s: hashlib.sha256(s.encode()).digest())
                )

            args = ["ocr", "--dataset-dir", tmp, "--model-dir", tmp]
            for options, count, pages in (
                ([], 3, 3),
                (["--ocr-per-language", "0"], 0, 5),
                (["--ocr-per-language", "1"], 1, 1),
            ):
                out = root / f"out-{count}"
                with self.subTest(options=options):
                    main([*args, "--out", str(out), *options])
                    summary = json.loads((out / "summary.json").read_text())
                    self.assertEqual(summary["ocr_per_language"], count)
                    items = (out / "items.jsonl").read_text().splitlines()
                    self.assertEqual(
                        [json.loads(item)["id"] for item in items],
                        [page for ids in groups for page in ids[:pages]],
                    )

    def test_ocr_normalization(self):
        self.assertEqual(score("ocr", "A!\n b", "a! b")["char_errors"], 1)
