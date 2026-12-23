import subprocess
import sys
import unittest

from bench.execution.options import LEVELS, arguments


class ExecutionTests(unittest.TestCase):
    def test_shell_and_plan_parity(self):
        for mode, workloads in LEVELS.items():
            for workload in workloads:
                with self.subTest(mode=mode, workload=workload):
                    shell = subprocess.check_output(
                        [sys.executable, "-m", "bench.execution.options", mode, workload, ""], text=True)
                    self.assertEqual(shell.split(), arguments(mode, workload))
                    if workload == "socratic":
                        self.assertIn("--no-stop-on-slo", shell)
                    self.assertEqual(arguments(mode, workload, [3, 9])[1], "3,9")

    def test_unsafe_levels(self):
        for invalid in [[0], ["1 --duration 0"], [1.5]]:
            with self.assertRaises(ValueError):
                arguments("quick", "socratic", invalid)
