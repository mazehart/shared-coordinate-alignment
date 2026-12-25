"""Resolve an independent cache directory and immutable packaged settings."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SCA_DATA_ROOT", Path.cwd() / "data")).expanduser().resolve()
RUNS = DATA_ROOT / "runs"
CONFIG = PROJECT / "configs"
THIRD_PARTY = PROJECT / "third_party"
WIDTHS = CONFIG / "selected_widths.csv"

def artifact(relative):
    """Resolve an experiment's original cache key without referring to source paths."""
    return RUNS / relative

def single_gpu_visible():
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return bool(selected) and "," not in selected and selected != "-1"
