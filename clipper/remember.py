"""Remember phase: save OBS Replay Buffer, copy to data/raw, trim window, 7-day cleanup."""

from __future__ import annotations

import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from .config import RAW_DIR, ensure_dirs
from .obs_client import OBSBridge

logger = logging.getLogger("clipper")

VIDEO_EXTS = {".mkv", ".mp4", ".mov", ".flv", ".ts"}


def cleanup_old_raw(retention_days: int = 7) -> int:
    """Delete raw replay files older than N days to keep D: drive from filling up."""
    ensure_dirs()
    cutoff = time.time() - retention_days * 86400
    removed = 0
    for item in RAW_DIR.iterdir():
        if item.is_file() and item.stat().st_mtime < cutoff:
            try:
                item.unlink()
                removed += 1
            except Exception as exc:
                logger.warning("Could not delete old raw file %s: %s", item.name, exc)
    if removed:
        logger.info("Cleaned up %d raw file(s) older than %d days.", removed, retention_days)
    return removed


def _newest_replay_file(replay_dir: Path, after_ts: float) -> Path | None:
    if not replay_dir.exists():
        return None
    candidates = [
        p
        for p in replay_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and p.stat().st_mtime >= after_ts - 2.0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def probe_duration(video_path: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    try:
        return float(res.stdout.strip())
    except Exception:
        return 0.0


def capture_from_obs(obs: OBSBridge, cfg: dict[str, Any], moment: dict[str, Any]) -> Path | None:
    """Wait for reaction, save OBS replay buffer, copy to data/raw, and trim to target window."""
    ensure_dirs()
    t_cfg = cfg.get("triggers", {})
    is_hotkey = bool(moment.get("is_hotkey"))
    after_s = 0.0 if is_hotkey else float(t_cfg.get("clip_after_seconds", 14))
    before_s = float(t_cfg.get("hotkey_clip_seconds", 50)) if is_hotkey else float(t_cfg.get("clip_before_seconds", 38))
    target_len = before_s + after_s

    if after_s > 0:
        logger.info("Waiting %.0fs for reaction before saving replay...", after_s)
        time.sleep(after_s)

    save_req_ts = time.time()
    if not obs.save_replay_buffer():
        return None

    replay_folder = Path(cfg.get("obs", {}).get("replay_folder", "")).expanduser()
    if not replay_folder or not replay_folder.exists():
        logger.error("OBS replay_folder is missing or unreachable: %s", replay_folder)
        return None

    src_file: Path | None = None
    for _ in range(20):
        src_file = _newest_replay_file(replay_folder, save_req_ts)
        if src_file:
            # Wait briefly to ensure OBS finished flushing file to disk
            size1 = src_file.stat().st_size
            time.sleep(0.5)
            if src_file.stat().st_size == size1 and size1 > 0:
                break
        time.sleep(0.5)

    if not src_file:
        logger.error("Timed out waiting for OBS replay file in %s", replay_folder)
        return None

    clip_id = moment["id"]
    raw_full = RAW_DIR / f"{clip_id}_full{src_file.suffix}"
    shutil.copy2(src_file, raw_full)

    # If OBS is on a remote shared folder, remove remote copy after copying locally if configured
    if str(replay_folder).startswith("\\\\"):
        try:
            src_file.unlink()
        except Exception:
            pass

    dur = probe_duration(raw_full)
    if dur > target_len + 2.0:
        trimmed = RAW_DIR / f"{clip_id}{src_file.suffix}"
        start_at = max(0.0, dur - target_len)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{start_at:.2f}",
                "-i",
                str(raw_full),
                "-map",
                "0",
                "-c",
                "copy",
                str(trimmed),
            ],
            capture_output=True,
            timeout=60,
        )
        if trimmed.exists() and trimmed.stat().st_size > 0:
            raw_full.unlink(missing_ok=True)
            cleanup_old_raw(int(cfg.get("render", {}).get("raw_retention_days", 7)))
            return trimmed

    cleanup_old_raw(int(cfg.get("render", {}).get("raw_retention_days", 7)))
    return raw_full
