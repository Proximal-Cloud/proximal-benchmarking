"""Locate configuration and resolve cached model snapshots."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def resolve_model_dir(repo_or_path: str) -> str:
    """Local folder for a model: a path as given, else its newest snapshot in the
    Hugging Face cache, else download it. Reading the cache folder directly works
    offline even when parts of the repo (e.g. an unused nemo/ folder) were skipped."""
    p = Path(repo_or_path).expanduser()
    if p.exists():
        return str(p)
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snaps = sorted((hf_home / "hub" / ("models--" + repo_or_path.replace("/", "--")) / "snapshots").glob("*/"),
                   key=lambda d: d.stat().st_mtime)
    if snaps:
        return str(snaps[-1])
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_or_path)


def load_yaml(name: str) -> dict:
    import yaml  # imported lazily so --help works without PyYAML

    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)
