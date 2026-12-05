"""GTA 6 AI Clipper — local-first live stream clipper."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Force all model/cache directories to stay inside this project folder on D:
_CACHE_DIR = ROOT_DIR / ".cache"
os.environ.setdefault("HF_HOME", str(_CACHE_DIR / "hf"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_CACHE_DIR / "hf" / "hub"))
os.environ.setdefault("TORCH_HOME", str(_CACHE_DIR / "torch"))
os.environ.setdefault("PIP_CACHE_DIR", str(_CACHE_DIR / "pip"))
os.environ.setdefault("TMP", str(_CACHE_DIR / "tmp"))
os.environ.setdefault("TEMP", str(_CACHE_DIR / "tmp"))

for _p in (_CACHE_DIR / "hf" / "hub", _CACHE_DIR / "torch", _CACHE_DIR / "tmp"):
    _p.mkdir(parents=True, exist_ok=True)
