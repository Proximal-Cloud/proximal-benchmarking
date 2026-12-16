"""Check the B70 launch commands without loading any models."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


class B70Profiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        for name in ("b70.sh", "env.sh"):
            shutil.copy(ROOT / "scripts" / name, scripts)
        for exe in (
            "asr/bin/python",
            "ocr/bin/python",
            "bench/bin/python",
            "tts/bin/python",
            "vllm/bin/vllm",
        ):
            stub = self.root / exe
            stub.parent.mkdir(parents=True)
            stub.write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                "print(json.dumps([os.environ['ZE_AFFINITY_MASK'], sys.argv[1:]]))\n"
            )
            stub.chmod(0o700)

    def launch(self, mode, gpu, *options):
        env = {
            "PATH": os.environ["PATH"],
            "DATA_ROOT": str(self.root),
            "VENVS": str(self.root),
            "NAYANA_INPUT": "input pages",
            "GPU_BACKEND": "xpu",
        }
        result = subprocess.run(
            ["bash", "scripts/b70.sh", mode, *options],
            cwd=self.root,
            env=env,
            check=True,
            text=True,
            capture_output=True,
        )
        mask, args = json.loads(result.stdout)
        self.assertEqual(mask, gpu)
        return args

    def test_socratic(self):
        args = self.launch("serve-llm", "0,1,2,3")
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "32")
        self.assertEqual(args[args.index("--max-num-batched-tokens") + 1], "512")
        args = self.launch("llm", "0,1,2,3")
        self.assertEqual(args[args.index("--concurrency") + 1], "21")
        profiles = yaml.safe_load((ROOT / "config/llm_targets.yaml").read_text())[
            "profiles"
        ]
        profile = profiles[args[args.index("--profile") + 1]]
        self.assertEqual(profile["summary_tokens"], 256)
        self.assertEqual(profile["compact_at_tokens"], 3328)
        self.assertEqual(profiles["socratic"]["summary_tokens"], 1500)

    def test_media(self):
        args = self.launch("asr", "3", "--seed", "1")
        self.assertEqual(args[args.index("--batch-size") + 1], "20")
        self.assertEqual(args[args.index("--batch-wait-ms") + 1], "40")
        self.assertEqual(args[-2:], ["--seed", "1"])
        args = self.launch("ocr", "2")
        self.assertIn("--checkpoint-decoder", args)
        self.assertIn("input pages/ids.txt", args)
        self.assertEqual(
            json.loads(args[args.index("--parser-kwargs") + 1])["max_new_tokens"], 256
        )
        args = self.launch("serve-tts", "2")
        self.assertEqual(args[args.index("--max-num-seqs") + 1], "16")
        args = self.launch("tts", "1")
        self.assertEqual(args[args.index("--decoder-device") + 1], "xpu")
