import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from bodhan_eval import asr_examples, evaluate, ocr_examples, score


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

    def test_ocr_sampling_and_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = []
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
                expected.extend(
                    sorted(ids, key=lambda s: hashlib.sha256(s.encode()).digest())[:3]
                )
            self.assertEqual([e.id for e in ocr_examples(root, 3)], expected)
            self.assertEqual(len(list(ocr_examples(root, None))), 10)
            self.assertEqual(score("ocr", "A!\n b", "a! b")["char_errors"], 1)
