import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.evidence.journal import Journal, reconcile, request
from bench.evidence.records import run_record
from bench.reporting.decision import session_point, tutor_rows
from bench.workloads.llm.scoring import rescore, score

POLICY = dict(llm_ttft_p95_s=3, llm_tpot_p95_ms=60, llm_min_joint_pass_fraction=.95,
              llm_max_error_fraction_exclusive=.01)


def fixture():
    requests = [dict(session="a" if i else "b", attempt=i, outcome="completed",
                     t_start=i, t_end=i+2, ttft_s=1, tpot_ms=58 if i else 72) for i in range(20)]
    return dict(concurrency=2, requests=requests, output_tok_per_s=100,
                measurement=score(requests, 2, 60, POLICY, available=True, warm=True))


class EvidenceTests(unittest.TestCase):
    def test_threshold_and_missing_evidence(self):
        level = fixture()
        m = level["measurement"]
        self.assertEqual(m["status"], "qualified")
        self.assertEqual(m["worst_client"]["joint_passed"], 0)
        self.assertEqual(rescore(level, POLICY), m)
        self.assertEqual(rescore(level, dict(POLICY, llm_tpot_p95_ms=80))["joint_passed"], 20)
        self.assertEqual(m["joint_passed"], 19)
        self.assertEqual(rescore(dict(level, requests=[]), POLICY)["status"], "insufficient evidence")
        level["requests"][1]["outcome"] = "timeout"
        m["completed"] -= 1
        self.assertEqual(rescore(level, POLICY)["status"], "failed")

    def test_missing_usage_never_qualifies_for_cost(self):
        level = fixture()
        data = dict(run={"criteria": POLICY}, levels=[level])
        self.assertEqual(session_point(data, POLICY), (level, True))
        level["requests"][0].update(tpot_ms=None, completion_tokens=None)
        live = score(level["requests"], 2, 60, POLICY, available=True, warm=True)
        self.assertEqual(live["status"], "insufficient evidence")
        self.assertEqual(next(tutor_rows(data, .2))["status"], live["status"])
        self.assertEqual(session_point(data, POLICY), (None, False))
        level["requests"] = []
        self.assertEqual(session_point(data, POLICY), (None, False))

    def test_invalid_or_duplicate_attempts_do_not_qualify(self):
        for bad in (None, {"completion_tokens": 1, "tpot_ms": -1}, {"request_id": "duplicate"},
                    {"session": "a", "attempt": 1}):
            with self.subTest(bad=bad):
                level = fixture()
                level["requests"][1]["request_id"] = "duplicate"
                level["requests"][0] = {**level["requests"][0], **bad} if bad else None
                self.assertEqual(rescore(level, POLICY)["status"], "insufficient evidence")

    def test_interrupt_and_retry(self):
        with tempfile.TemporaryDirectory() as d:
            run = run_record("test", POLICY, {})
            log = Journal(Path(d)/"out.json", run)
            log.write("started", request_id="1")
            log.write("finished", **request(dict(request_id="1", ok=False, error="request_timeout", reply="private")))
            log.write("started", request_id="2", retry_of="1")
            log.file.write('{"partial":')
            log.file.close()
            path = Path(d)/run["journal"]
            self.assertNotIn("private", path.read_text())
            rows = reconcile(path)
            self.assertEqual([r["outcome"] for r in rows], ["timeout", "unfinished"])
            self.assertEqual(rows[1]["retry_of"], "1")
            self.assertTrue(rows[0]["retry_eligible"])
            self.assertFalse(request(dict(request_id="2", retry_of="1", ok=False,
                                          error="request_timeout"))["retry_eligible"])
