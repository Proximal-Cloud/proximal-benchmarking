import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.datasets.bodhan import main, score


class BodhanDatasetsTest(unittest.TestCase):
    def setUp(self):
        self.torch = Mock()
        self.torch.inference_mode.return_value = lambda fn: fn
        self.enterContext(patch.object(sys, "path", sys.path.copy()))
        self.enterContext(patch.dict(sys.modules, torch=self.torch))

    def test_asr_long_form_and_pooled_scores(self):
        asr = Mock()
        long_form = Mock()
        long_form.transcribe_long.side_effect = ["one two three", ""]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, indic_transcribe=asr, long_form=long_form),
        ):
            root = Path(tmp)
            rows = [
                {
                    "id": str(i),
                    "lang": "gom",
                    "source": "test",
                    "audio": f"{i}.wav",
                    "text": text,
                }
                for i, text in enumerate(["One, TWO three.", "Four"])
            ]
            (root / "manifest.jsonl").write_text("\n".join(map(json.dumps, rows)))
            out = root / "out"
            main(["asr", "--dataset-dir", tmp, "--model-dir", tmp, "--out", str(out)])
            loader = asr.IndicTranscribe.from_pretrained
            loader.assert_called_once_with(tmp, device="xpu", dtype=self.torch.float16)
            long_form.transcribe_long.assert_any_call(
                loader.return_value, str(root / "0.wav"), "kok"
            )
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(
                summary["model_settings"], {"decoder": "long_form", "dtype": "float16"}
            )
            pooled = next(r for r in summary["scores"] if r["group"] == ["all"])
            self.assertEqual((pooled["wer"], pooled["empty"]), (0.25, 1))
            self.assertEqual(pooled["cer"], 4 / 17)

    def test_ocr_sampling(self):
        ocr = Mock()
        loader = ocr.IndicOCR.from_pretrained
        model = loader.return_value
        model.parse.return_value = {"markdown": "page"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, indic_ocr=ocr),
            patch("bench.datasets.bodhan.use_checkpoint_decoder") as decoder,
        ):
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
                    loader.assert_called_with(tmp, device="xpu", max_new_tokens=128)
                    backend = model.recognizer.backend
                    decoder.assert_called_with(backend.processor, root)
                    self.assertEqual(backend.batch_size, 8)
                    self.assertEqual(
                        summary["model_settings"],
                        {
                            "decoder": "checkpoint",
                            "crop_batch_size": 8,
                            "max_new_tokens": 128,
                        },
                    )
                    self.assertEqual(summary["ocr_per_language"], count)
                    items = (out / "items.jsonl").read_text().splitlines()
                    self.assertEqual(
                        [json.loads(item)["id"] for item in items],
                        [page for ids in groups for page in ids[:pages]],
                    )

    def test_ocr_requires_configurable_crop_batches(self):
        ocr = Mock()
        backend = ocr.IndicOCR.from_pretrained.return_value.recognizer.backend
        del backend.batch_size
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, indic_ocr=ocr),
        ):
            out = Path(tmp) / "out"
            with self.assertRaisesRegex(ValueError, "crop batch size"):
                main(
                    ["ocr", "--dataset-dir", tmp, "--model-dir", tmp, "--out", str(out)]
                )
            self.assertFalse((out / "summary.json").exists())

    def test_ocr_normalization(self):
        self.assertEqual(score("ocr", "A!\n b", "a! b")["char_errors"], 1)
