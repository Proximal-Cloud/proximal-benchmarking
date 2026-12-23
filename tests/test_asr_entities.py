import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.workloads.asr.entities import matches, score
from bench.workloads.asr.voicearena_score import matched


def label(text, start=0):
    return {
        "text": text,
        "kind": "value",
        "aliases": [],
        "start": start,
        "end": start + len(text),
    }


class EntityScoringTest(unittest.TestCase):
    def test_values_and_repeated_mentions(self):
        self.assertEqual(matches([label("0.5"), label("5")], "०.५"), (True, False))
        self.assertEqual(matches([label("5")], ".5"), (False,))
        self.assertEqual(matches([label("रानी")], "पुरानी"), (False,))
        self.assertEqual(matches([label("राजू"), label("राजू")], "राजू"), (True, False))

    def test_offered_denominator(self):
        annotations = {
            "language": "hi",
            "clips": [
                {"clip": "a", "reference": "5", "entities": [label("5")]},
                {"clip": "b", "reference": "", "entities": []},
            ],
        }
        rows = [
            {"id": f"2-{i}", "language": "hi", "clip": "a", "text": "5", "e2e_s": t}
            for i, t in enumerate((1, 3))
        ]
        rows.extend(
            [
                {"id": "2-2", "language": "hi", "clip": "a", "error": "timeout"},
                {"id": "2-3", "language": "hi", "clip": "b", "error": "timeout"},
            ]
        )
        result = score(annotations, rows, 2)["2"]
        self.assertEqual(
            (result["tsr"], result["entity_accuracy"], result["on_time_tsr"]),
            (1, 1, 1 / 3),
        )
        with self.assertRaises(ValueError):
            score(annotations, rows * 2, 2)

    def test_public_join_requires_full_eligible_set(self):
        meta = [{"clip": x, "eligible": True} for x in ("a", "b")]
        with self.assertRaises(ValueError):
            matched(meta, [{"clip": "a"}] * 2)
