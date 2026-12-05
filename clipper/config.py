"""Configuration and secrets loader."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from . import ROOT_DIR

CONFIG_PATH = ROOT_DIR / "config.toml"
ENV_PATH = ROOT_DIR / ".env"
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CLIPS_DIR = DATA_DIR / "clips"
LOGS_DIR = DATA_DIR / "logs"
MODELS_DIR = ROOT_DIR / "models"
LOOKS_DIR = ROOT_DIR / "looks"
DB_PATH = DATA_DIR / "clips.json"
VIRAL_MEMORY_PATH = DATA_DIR / "viral_memory.json"
TRENDS_CACHE_PATH = DATA_DIR / "trends_cache.json"
SEO_CACHE_PATH = DATA_DIR / "seo_tags_cache.json"
UPLOADS_MD_PATH = DATA_DIR / "UPLOADED.md"


def ensure_dirs() -> None:
    """Create all local data and model directories."""
    for path in (DATA_DIR, RAW_DIR, CLIPS_DIR, LOGS_DIR, MODELS_DIR, LOOKS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_env() -> None:
    """Load secrets from .env without overriding explicit environment variables."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)


def load_config() -> dict[str, Any]:
    """Load config.toml and return it as a dictionary."""
    ensure_dirs()
    load_env()
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing config.toml at {CONFIG_PATH}")
    with CONFIG_PATH.open("rb") as f:
        return tomllib.load(f)


def get_secret(name: str) -> str:
    """Read a secret from environment (.env), returning empty string if unset."""
    load_env()
    return os.environ.get(name, "").strip()


def _collect_keys(single_prefix: str, multi_name: str) -> list[str]:
    """Collect deduplicated API keys from `<multi_name>` and `<single_prefix>(_1..10)`."""
    load_env()
    keys: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        k = val.strip()
        if k and k not in seen:
            seen.add(k)
            keys.append(k)

    for part in os.environ.get(multi_name, "").split(","):
        _add(part)

    _add(os.environ.get(single_prefix, ""))
    for i in range(1, 11):
        _add(os.environ.get(f"{single_prefix}_{i}", ""))
    return keys


def get_gemini_api_keys() -> list[str]:
    """Return all configured Gemini API keys in priority order (deduplicated)."""
    return _collect_keys("GEMINI_API_KEY", "GEMINI_API_KEYS")


def get_groq_api_keys() -> list[str]:
    """Return all configured Groq API keys (also accepts GROK_API_KEY if it starts with gsk_)."""
    keys = _collect_keys("GROQ_API_KEY", "GROQ_API_KEYS")
    for k in _collect_keys("GROK_API_KEY", "GROK_API_KEYS"):
        if k.startswith("gsk_") and k not in keys:
            keys.append(k)
    return keys


def get_xai_api_keys() -> list[str]:
    """Return all configured xAI Grok API keys (XAI_API_KEY or non-gsk_ GROK_API_KEY)."""
    keys = _collect_keys("XAI_API_KEY", "XAI_API_KEYS")
    for k in _collect_keys("GROK_API_KEY", "GROK_API_KEYS"):
        if not k.startswith("gsk_") and k not in keys:
            keys.append(k)
    return keys
