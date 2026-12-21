"""Load levels and exposure for both shell and plan runs."""
import re
import sys
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[2] / "config" / "llm_targets.yaml"
_PUBLIC = yaml.safe_load(CONFIG.read_text())["standard_bench"]["concurrency"]
LEVELS = {
    "quick": {"socratic": [2, 8], "chatbot_sharegpt": [2, 8], "tts": [1, 8, 32], "ocr": [1, 4]},
    "full": {"socratic": [2, 4, 8, 16], "chatbot_sharegpt": _PUBLIC, "tts": [1, 4, 8, 16, 32, 64], "ocr": [1, 2, 4, 8]},
}


def arguments(mode: str, workload: str, levels=None) -> list[str]:
    values = ",".join(map(str, levels or LEVELS[mode][workload]))
    if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*)*", values):
        raise ValueError("concurrency must be a comma-separated list of positive integers")
    quick = mode == "quick"
    flags = ["--workers" if workload == "ocr" else "--concurrency", values]
    if workload == "socratic":
        flags += ["--duration", "120" if quick else "300", "--warmup-turns", "1" if quick else "2", "--no-stop-on-slo"]
    elif workload == "tts":
        flags += ["--duration", "40" if quick else "120", "--warmup", "10" if quick else "20"]
    elif quick:
        flags += ["--pages-per-worker", "5"] if workload == "ocr" else ["--num-prompts", "40"]
    return flags


if __name__ == "__main__":
    mode, workload, override = sys.argv[1:]
    try:
        print(*arguments(mode, workload, override.split(",") if override else None))
    except ValueError as exc:
        sys.exit(str(exc))
