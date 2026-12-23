import unittest

from app.comparison import cost_change


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.base = dict(protocols={"tutor": "one"}, policy={"ms": 60}, volumes={"turns": 20},
                         profiles={"compaction": True}, days_per_month=30, usd_per_gpu_hour=.2,
                         utilization=.3, gpu_seconds_per_day=360, quality_basis=["v1"])

    def test_common_price(self):
        candidate = dict(self.base, gpu_seconds_per_day=180, usd_per_gpu_hour=.6, utilization=.15)
        change = cost_change(candidate, self.base)
        self.assertAlmostEqual(change["month"], 1)
        self.assertAlmostEqual(change["baseline_month"], 2)
        self.assertEqual(change["delta"], -.5)

    def test_no_winner(self):
        for field, different in dict(policy={"ms": 80}, volumes={}, profiles={}, protocols={"ocr": "two"},
                                     quality_basis=[], missing=["OCR"], below_floor=["ASR"]).items():
            with self.subTest(field=field):
                result = cost_change({**self.base, field: different}, self.base)
                self.assertIsNone(result["delta"])
                self.assertIsNone(result["cheaper"])
                self.assertTrue(result["note"])
