"""Check module entry points without loading models or running inference."""
import os
import subprocess
import sys
import unittest

from bench.core.config import ROOT, load_yaml


def command_modules():
    for source in sorted((ROOT / "bench").rglob("*.py")):
        if 'if __name__ == "__main__"' in source.read_text(encoding="utf-8"):
            yield ".".join(source.relative_to(ROOT).with_suffix("").parts).removesuffix(".__main__")


class PackageTests(unittest.TestCase):
    def test_registry_commands(self):
        commands = set(command_modules())
        for name, workload in load_yaml("models.yaml")["workloads"].items():
            if workload.get("planned"):
                continue
            with self.subTest(workload=name):
                self.assertIn(workload["module"], commands)

    def test_module_startup(self):
        arguments = {
            "bench.core.hardware": ["gpu-count"],
            "bench.execution.options": ["quick", "socratic", ""],
        }
        for module in command_modules():
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", module, *arguments.get(module, ["--help"])],
                    cwd=ROOT, env={**os.environ, "GPU_BACKEND": "none"},
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
