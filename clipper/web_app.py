"""Local Review Page & Live Watcher Server (http://127.0.0.1:8770).

Includes the Task 1-8 review workflow: dynamic VOD clip counts, live trend
research, viral memory lessons, gated 8+/10 viral packs, uploaded markers, an
interactive facecam crop editor, and clip-type filters.
"""

from __future__ import annotations

import ctypes
import json
import logging
import mimetypes
import subprocess
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import upload_status
from .analytics import sync_uploaded_clip_stats
from .config import CLIPS_DIR, UPLOADS_MD_PATH, load_config
from .covers import generate_cover_options
from .cut import list_looks
from .face_detect import detect_face_box
from .highlights import classify_clip, list_categories
from .obs_client import OBSBridge
from .pipeline import (
    build_upload_plan,
    handle_live_moment,
    process_old_stream,
    process_raw_clip,
    reanalyze_clip,
    rerank_legacy,
    rerender_clip,
    upload_ranked_clips,
)
from .store import (
    annotate_parts,
    cleanup_clips,
    cover_path_for,
    delete_clip,
    delete_clips,
    get_clip,
    list_clips,
    mark_uploaded,
    migrate_clips,
    render_upload_markdown,
    setup_logging,
    update_clip,
)
from .seo_tags import context_for_prompt as seo_context_for_prompt
from .seo_tags import get_seo_profile, seo_summary
from .titles import normalize_existing_titles, unique_title_for
from .trends import context_for_prompt, get_trending_context, trend_summary
from .triggers import TriggerEngine
from .understand import suggest_best_upload_time
from .upload_timing import assign_missing_times, best_time_for_clip
from .viral_memory import build_memory_context, learn_clip, memory_stats, record_feedback
from .viral_pack import build_viral_pack
from .youtube_upload import set_video_thumbnail, upload_private_short

logger = logging.getLogger("clipper")

# --- Manual upload queue -----------------------------------------------------
# Clicking Upload while another clip is uploading now queues the clip instead of
# returning 409. One worker drains the queue sequentially; upload_status shows
# every queued clip in the progress panel.
_UPLOAD_QUEUE: list[dict[str, str]] = []
_UPLOAD_QUEUE_LOCK = threading.Lock()
_UPLOAD_QUEUE_ACTIVE = False


def _queue_depth() -> int:
    with _UPLOAD_QUEUE_LOCK:
        return len(_UPLOAD_QUEUE)


def _enqueue_manual_upload(
    clip_id: str, title: str, cfg: dict[str, Any], game_name: str
) -> dict[str, Any]:
    """Queue a clip for upload and start the worker when it is idle."""
    global _UPLOAD_QUEUE_ACTIVE
    with _UPLOAD_QUEUE_LOCK:
        current = upload_status.snapshot()
        offset = 1 if current.get("active") and current.get("kind") == "manual-queue" else 0
        # A clip that is already uploading (popped from the queue) must not be
        # queued a second time by repeat clicks on the same card.
        running = {
            str(item.get("id") or "")
            for item in (current.get("items") or [])
            if str(item.get("status") or "") in ("pending", "uploading", "done")
        }
        if clip_id in running:
            position = next(
                (
                    idx + 1
                    for idx, item in enumerate(current.get("items") or [])
                    if str(item.get("id") or "") == clip_id
                ),
                1,
            )
            return {"position": position, "already_queued": True, "started": False}
        for index, item in enumerate(_UPLOAD_QUEUE):
            if item["id"] == clip_id:
                return {"position": index + 1 + offset, "already_queued": True, "started": False}
        _UPLOAD_QUEUE.append({"id": clip_id, "title": title})
        position = len(_UPLOAD_QUEUE) + offset
        start = not _UPLOAD_QUEUE_ACTIVE
        _UPLOAD_QUEUE_ACTIVE = True
    if start:
        threading.Thread(
            target=_manual_upload_worker,
            args=(cfg, game_name),
            daemon=True,
            name="manual-upload-queue",
        ).start()
    return {"position": position, "already_queued": False, "started": start}


def _manual_upload_worker(cfg: dict[str, Any], game_name: str) -> None:
    """Drain queued manual uploads one at a time."""
    global _UPLOAD_QUEUE_ACTIVE
    while True:
        with _UPLOAD_QUEUE_LOCK:
            if not _UPLOAD_QUEUE:
                _UPLOAD_QUEUE_ACTIVE = False
                return
            job = _UPLOAD_QUEUE.pop(0)
        # Serialise behind a non-queue job (auto-upload top N) without losing
        # the queued item.
        waited = 0
        while upload_status.active_kind() not in ("", "manual-queue") and waited < 3600:
            time.sleep(1.0)
            waited += 1
        try:
            _run_queued_upload(job["id"], cfg, game_name)
        except Exception:
            logger.exception("Queued upload crashed for %s", job["id"])
        with _UPLOAD_QUEUE_LOCK:
            has_more = bool(_UPLOAD_QUEUE)
        if not has_more:
            upload_status.finish("Upload queue complete")


def _run_queued_upload(clip_id: str, cfg: dict[str, Any], game_name: str) -> None:
    """Upload one queued clip, recording success/failure on the clip and panel."""
    clip = get_clip(clip_id)
    if not clip:
        logger.warning("Queued upload skipped: clip %s no longer exists.", clip_id)
        return
    if clip.get("youtube_video_id") or clip.get("youtube_status") == "uploaded":
        logger.info("Queued upload skipped for %s: already uploaded.", clip_id)
        return
    vpath = Path(str(clip.get("output_path") or ""))
    if not vpath.exists():
        message = "Clip has no rendered MP4 on disk."
        update_clip(clip_id, {"youtube_status": "error", "error": message})
        logger.error("Queued upload skipped for %s: %s", clip_id, message)
        return

    vsize = vpath.stat().st_size
    title_str = str(clip.get("title") or f"{game_name} Short {clip_id}")
    others = [c for c in list_clips() if str(c.get("id") or "") != str(clip_id)]
    unique_title = unique_title_for(
        {**clip, "title": title_str},
        [str(c.get("title") or "") for c in others],
        cfg,
    )
    if unique_title and unique_title != title_str:
        update_clip(clip_id, {"title": unique_title})
        title_str = unique_title
        clip = get_clip(clip_id) or clip

    thumb_match = cover_path_for(clip)
    auto_cover = bool((cfg.get("youtube", {}) or {}).get("auto_cover_on_upload", True))
    if thumb_match is None and auto_cover:
        try:
            new_covers = generate_cover_options(clip)
            sel_cov = int(clip.get("selected_cover") or 1)
            update_clip(clip_id, {"covers": new_covers, "selected_cover": sel_cov})
            clip = get_clip(clip_id) or clip
            thumb_match = cover_path_for(clip)
        except Exception as exc:
            logger.warning("Cover generation before upload failed for %s: %s", clip_id, exc)

    added = upload_status.add_items(
        "manual-queue",
        [{"id": clip_id, "title": title_str, "bytes": vsize}],
        f"Uploading {title_str}...",
    )
    if added.get("already_queued"):
        return
    upload_status.item_started(clip_id)
    update_clip(clip_id, {"youtube_status": "uploading", "error": ""})
    try:
        outcome = upload_private_short(
            vpath,
            title_str,
            clip.get("hashtags", []),
            cfg,
            description_extra=clip.get("description", ""),
            tags=clip.get("tags", []),
            on_progress=lambda sent, total, cid=clip_id: upload_status.progress(cid, sent, total),
            thumbnail_path=thumb_match,
        )
        mark_uploaded(clip_id, outcome.video_id)
        update_clip(clip_id, {"thumbnail_status": outcome.thumbnail_status})
        learn_clip(get_clip(clip_id) or clip, outcome="viral")
        upload_status.item_done(clip_id, outcome.video_id)
        logger.info("Queued upload finished for %s: https://youtu.be/%s", clip_id, outcome.video_id)
    except Exception as exc:
        logger.error("Queued upload failed for %s: %s", clip_id, exc)
        update_clip(clip_id, {"youtube_status": "error", "error": str(exc)})
        upload_status.item_failed(clip_id, str(exc))


def _keep_windows_awake(enable: bool = True) -> None:
    """Prevent Windows from sleeping while the clipper is running."""
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ES_DISPLAY_REQUIRED = 0x00000002
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _ensure_raw_frame(clip_id: str, clip: dict[str, Any]) -> Path | None:
    """Return a cached JPG of the raw clip for the facecam crop editor."""
    jpg = CLIPS_DIR / f"{clip_id}_raw.jpg"
    if jpg.exists() and jpg.stat().st_size > 0:
        return jpg
    raw_path = str(clip.get("raw_path", "") or "")
    if raw_path and Path(raw_path).exists():
        subprocess.run(
            ["ffmpeg", "-y", "-ss", "3", "-i", raw_path, "-frames:v", "1", str(jpg)],
            capture_output=True,
            timeout=20,
        )
        if jpg.exists() and jpg.stat().st_size > 0:
            return jpg
    return None


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>GTA 6 AI Clipper - Review</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg: #09090b;
    --card: #111318;
    --card-soft: #161920;
    --border: rgba(255, 255, 255, 0.08);
    --border-hover: rgba(255, 255, 255, 0.18);
    --text: #f4f4f5;
    --muted: #9ca3af;
    --accent: #b8ff3c;
    --danger: #ff4d6d;
    --warn: #ffb703;
    --green: #22c55e;
    --blue: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background-color: var(--bg);
    background-image: radial-gradient(rgba(255, 255, 255, 0.06) 1px, transparent 1px);
    background-size: 24px 24px;
    color: var(--text);
    -webkit-font-smoothing: antialiased;
    font-variant-numeric: tabular-nums;
  }
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.12); border-radius: 999px; }
  ::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.22); }

  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 14px 24px;
    border-bottom: 1px solid var(--border);
    background: rgba(9, 9, 11, 0.82);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 15px;
    letter-spacing: -0.02em;
    background: rgba(24, 24, 27, 0.85);
    border: 1px solid var(--border);
    padding: 7px 14px 7px 10px;
    border-radius: 999px;
  }
  .brand-mark {
    width: 22px;
    height: 22px;
    border-radius: 50%;
    background: var(--accent);
    color: #09090b;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .brand span { color: var(--accent); }
  .lamps {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    font-size: 12px;
    font-weight: 500;
    background: rgba(24, 24, 27, 0.85);
    border: 1px solid var(--border);
    padding: 5px 8px;
    border-radius: 999px;
  }
  .lamp {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    color: var(--muted);
    background: rgba(255, 255, 255, 0.03);
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: #52525b; }
  .dot.on { background: var(--green); box-shadow: 0 0 6px rgba(34, 197, 94, 0.65); }
  .actions { display: flex; gap: 10px; align-items: center; }

  button {
    cursor: pointer;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 14px;
    font-family: inherit;
    font-weight: 500;
    font-size: 13px;
    background: #1a1d24;
    color: var(--text);
    transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
  }
  button:hover:not(:disabled) { background: #232730; border-color: var(--border-hover); }
  button.primary {
    background: var(--accent);
    color: #09090b;
    border-color: transparent;
    font-weight: 600;
  }
  button.primary:hover:not(:disabled) { background: #c6ff5e; border-color: transparent; }
  header .actions button.primary { border-radius: 999px; padding: 9px 18px; }
  button.danger { background: rgba(255, 77, 109, 0.14); color: #ff8097; border-color: rgba(255, 77, 109, 0.3); }
  button.danger:hover:not(:disabled) { background: rgba(255, 77, 109, 0.24); border-color: rgba(255, 77, 109, 0.5); }
  button.green { background: rgba(34, 197, 94, 0.16); color: #86efac; border-color: rgba(34, 197, 94, 0.35); }
  button.green:hover:not(:disabled) { background: rgba(34, 197, 94, 0.25); border-color: rgba(34, 197, 94, 0.55); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }

  main { max-width: 1280px; margin: 0 auto; padding: 24px 24px 64px; }
  .meter-bar { display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  .insight-row { display: grid; grid-template-columns: 1.6fr 1fr; gap: 16px; margin-bottom: 24px; }
  .panel {
    background: rgba(17, 19, 24, 0.9);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
  }
  .panel h3 {
    margin: 0 0 10px 0;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }
  .bar-wrap { position: relative; height: 10px; background: #09090b; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #22c55e, #eab308, #ef4444); transition: width 0.1s linear; }
  .thresh-line { position: absolute; top: 0; bottom: 0; width: 2px; background: #fff; }
  .vod-row { display: flex; gap: 8px; }
  .vod-row input {
    flex: 1;
    background: #09090b;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 12px;
    color: var(--text);
    font-family: inherit;
    font-size: 13px;
    outline: none;
    transition: border-color 0.15s ease;
  }
  .vod-row input:focus { border-color: rgba(184, 255, 60, 0.5); }
  .hint { font-size: 12px; color: var(--muted); margin-top: 8px; line-height: 1.45; }

  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 18px; }
  .chip {
    border: 1px solid var(--border);
    background: rgba(17, 19, 24, 0.85);
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    color: var(--muted);
  }
  .chip:hover { color: var(--text); border-color: var(--border-hover); }
  .chip.active {
    background: rgba(184, 255, 60, 0.1);
    border-color: rgba(184, 255, 60, 0.45);
    color: var(--accent);
    font-weight: 600;
  }
  .chip-count {
    display: inline-block;
    margin-left: 6px;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.06);
    color: var(--text);
  }
  .chip.active .chip-count {
    background: rgba(184, 255, 60, 0.2);
    color: var(--accent);
  }

  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 16px; }
  .tile {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    cursor: pointer;
    transition: border-color 0.15s ease, background-color 0.15s ease;
    position: relative;
  }
  .tile:hover { border-color: var(--border-hover); background: var(--card-soft); }
  .tile.uploaded { border-color: rgba(34, 197, 94, 0.4); }
  .tile.selecting .yt-pill, .tile.selecting .part-pill { display: none; }
  .tile.selected { border-color: var(--accent); background: rgba(184, 255, 60, 0.07); }
  .tile.selected::after {
    content: ""; position: absolute; inset: 0; border: 2px solid var(--accent);
    border-radius: 14px; pointer-events: none;
  }
  .tile-check {
    position: absolute; top: 10px; left: 10px; z-index: 6;
    width: 24px; height: 24px; border-radius: 7px;
    border: 2px solid rgba(255, 255, 255, 0.65);
    background: rgba(9, 9, 11, 0.72);
    display: flex; align-items: center; justify-content: center;
    font-size: 15px; font-weight: 800; line-height: 1; color: #04120a;
    backdrop-filter: blur(4px);
  }
  .tile.selected .tile-check { background: var(--accent); border-color: var(--accent); }
  .chip:disabled, button.danger:disabled { opacity: 0.45; cursor: default; }
  .tile-thumb {
    aspect-ratio: 9/16;
    max-height: 290px;
    width: 100%;
    background: #07080b;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
  }
  .tile-thumb video { width: 100%; height: 100%; object-fit: cover; }
  .score-badge {
    position: absolute;
    top: 10px;
    right: 10px;
    background: rgba(9, 9, 11, 0.78);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    padding: 4px 10px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12px;
  }
  .score-badge.good { border-color: rgba(184, 255, 60, 0.55); color: var(--accent); }
  .yt-pill {
    position: absolute;
    top: 10px;
    left: 10px;
    font-size: 10px;
    font-weight: 700;
    padding: 4px 9px;
    border-radius: 999px;
    background: rgba(9, 9, 11, 0.78);
    backdrop-filter: blur(8px);
    border: 1px solid var(--border);
    letter-spacing: 0.05em;
  }
  .yt-pill.uploaded { background: var(--green); color: #04120a; border-color: transparent; }
  .part-pill {
    position: absolute;
    bottom: 10px;
    left: 10px;
    font-size: 10px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(61, 92, 255, 0.92);
    color: #eaf0ff;
    letter-spacing: 0.04em;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.45);
    white-space: nowrap;
  }
  .part-pill.manual { background: rgba(255, 255, 255, 0.16); color: var(--text); }
  .teaser-card {
    margin-top: 10px;
    padding: 10px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: rgba(61, 92, 255, 0.06);
  }
  .teaser-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .teaser-head label { margin: 0; font-size: 12px; color: var(--text); display: flex; align-items: center; gap: 6px; }
  .teaser-badge {
    font-size: 10px; font-weight: 700; letter-spacing: 0.05em;
    border-radius: 999px; padding: 3px 9px;
    background: rgba(255, 255, 255, 0.12); color: var(--muted);
  }
  .teaser-badge.on { background: rgba(52, 211, 153, 0.18); color: #6ee7b7; }
  .teaser-badge.warn { background: rgba(245, 158, 11, 0.18); color: #fbbf24; }
  .teaser-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }
  .teaser-summary { margin-top: 8px; font-size: 11px; line-height: 1.45; color: var(--muted); }
  .teaser-mini {
    font-size: 10px; font-weight: 700; letter-spacing: 0.04em;
    border-radius: 999px; padding: 2px 8px;
    background: rgba(245, 158, 11, 0.16); color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.35);
  }
  .part-tag {
    font-size: 11px;
    font-weight: 700;
    border: 1px solid rgba(61, 92, 255, 0.5);
    background: rgba(61, 92, 255, 0.14);
    color: #9db0ff;
    border-radius: 999px;
    padding: 3px 10px;
    white-space: nowrap;
  }
  .part-tag.manual { border-color: var(--border); background: rgba(255, 255, 255, 0.04); color: var(--muted); }
  .tile-body { padding: 14px; }
  .tile-title { font-weight: 600; font-size: 14px; margin-bottom: 8px; line-height: 1.35; color: var(--text); }
  .tile-meta { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .cat-badge {
    font-size: 11px;
    border: 1px solid var(--border);
    background: rgba(56, 189, 248, 0.08);
    border-radius: 999px;
    padding: 2px 9px;
    color: var(--blue);
    white-space: nowrap;
  }

  .modal {
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.76);
    backdrop-filter: blur(6px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
    z-index: 50;
  }
  .modal.open { display: flex; }
  .modal-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    max-width: 1120px;
    width: 100%;
    max-height: 92vh;
    overflow-y: auto;
    display: grid;
    grid-template-columns: 360px 1fr;
    gap: 22px;
    padding: 22px;
  }
  .modal-card video { width: 100%; border-radius: 12px; background: #000; border: 1px solid var(--border); }
  .field { margin-bottom: 14px; }
  .field label { display: block; font-size: 12px; font-weight: 500; color: var(--muted); margin-bottom: 5px; }
  .field input, .field textarea, .field select {
    width: 100%;
    background: #09090b;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 11px;
    color: var(--text);
    font-family: inherit;
    font-size: 13px;
    outline: none;
    transition: border-color 0.15s ease;
  }
  .field input:focus, .field textarea:focus, .field select:focus { border-color: rgba(184, 255, 60, 0.5); }
  .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .uploaded-banner {
    display: none;
    background: rgba(34, 197, 94, 0.1);
    border: 1px solid rgba(34, 197, 94, 0.4);
    color: #86efac;
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 12px;
    margin-bottom: 12px;
    font-weight: 600;
  }
  .uploaded-banner.show { display: block; }
  .viral-panel { border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 14px; background: #0c0e13; }
  .viral-panel h4 { margin: 0 0 10px; font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); }
  .viral-panel.locked { border-color: rgba(255, 183, 3, 0.35); }
  .viral-panel.locked h4 { color: var(--warn); }
  .viral-field { margin-bottom: 10px; }
  .viral-field .vlabel { display: flex; justify-content: space-between; align-items: center; font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }
  .viral-field .vvalue { font-size: 12px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; background: #09090b; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .viral-field .vvalue.tags { color: var(--blue); }
  .copy-btn { padding: 3px 9px !important; font-size: 11px !important; background: #1a1d24 !important; border-radius: 6px !important; }
  .preview-panel { margin-top: 14px; border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; background: #0c0e13; }
  .preview-title { font-size: 11px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); display: flex; justify-content: space-between; gap: 8px; align-items: baseline; }
  .preview-title span { color: var(--accent); text-transform: none; letter-spacing: 0; font-size: 11px; text-align: right; }
  .preview-stage { display: flex; justify-content: center; margin-top: 10px; }
  #layout-preview { width: 100%; max-width: 236px; height: auto; aspect-ratio: 9 / 16; border-radius: 10px; border: 1px solid var(--border); background: #000; }
  .preview-legend { font-size: 11px; color: var(--muted); margin-top: 10px; line-height: 1.5; }
  .preview-legend b { color: var(--accent); }
  .site-footer { margin: 18px 0 6px; padding: 16px 4px 8px; border-top: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
  .site-footer .credit { display: inline-flex; align-items: center; gap: 6px; }
  .site-footer .credit strong { color: var(--accent); font-weight: 700; letter-spacing: 0.01em; }
  .site-footer .credit .heart { color: #ff6b8a; }
  .site-footer .foot-meta { font-size: 11px; opacity: 0.85; }
  .brand-sub { display: block; margin-top: 4px; font-size: 10px; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); }
  .brand-sub b { color: var(--text); font-weight: 700; }
  .rank-box { border: 1px solid var(--border); background: #0c0e13; border-radius: 12px; padding: 12px 14px; margin-bottom: 14px; }
  .rank-head { display: flex; flex-wrap: wrap; gap: 8px; align-items: baseline; font-size: 12px; }
  .rank-head strong { font-size: 15px; color: var(--accent); }
  .rank-head span { color: var(--muted); }
  .rank-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 6px; }
  .rank-chip { font-size: 11px; border: 1px solid var(--border); border-radius: 999px; padding: 2px 9px; color: var(--muted); background: rgba(255, 255, 255, 0.02); }
  .rank-chip.good { border-color: rgba(184, 255, 60, 0.45); color: var(--accent); background: rgba(184, 255, 60, 0.08); }
  .rank-chip.bad { border-color: rgba(255, 77, 109, 0.45); color: var(--danger); background: rgba(255, 77, 109, 0.08); }
  .rank-line { font-size: 12px; color: var(--muted); line-height: 1.5; margin-top: 5px; }
  .trend-tags { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
  .trend-tags span { font-size: 11px; border: 1px solid var(--border); background: rgba(56, 189, 248, 0.06); border-radius: 999px; padding: 3px 9px; color: var(--blue); }
  .trend-list { font-size: 13px; line-height: 1.55; }
  .trend-list a { color: var(--text); text-decoration: none; }
  .trend-list a:hover { color: var(--accent); }
  .fc-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
  .fc-handle { position: absolute; width: 12px; height: 12px; background: var(--accent); border: 2px solid #09090b; border-radius: 3px; }
  .fc-handle.nw { left: -6px; top: -6px; cursor: nwse-resize; }
  .fc-handle.n { left: calc(50% - 6px); top: -6px; cursor: ns-resize; }
  .fc-handle.ne { right: -6px; top: -6px; cursor: nesw-resize; }
  .fc-handle.e { right: -6px; top: calc(50% - 6px); cursor: ew-resize; }
  .fc-handle.se { right: -6px; bottom: -6px; cursor: nwse-resize; }
  .fc-handle.s { left: calc(50% - 6px); bottom: -6px; cursor: ns-resize; }
  .fc-handle.sw { left: -6px; bottom: -6px; cursor: nesw-resize; }
  .fc-handle.w { left: -6px; top: calc(50% - 6px); cursor: ew-resize; }
  #fc-box { touch-action: none; }
  .upload-panel {
    display: none;
    background: rgba(17, 19, 24, 0.94);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 18px;
  }
  .upload-panel.show { display: block; }
  .upload-panel.active { border-color: rgba(184, 255, 60, 0.4); }
  .upload-panel.done { border-color: rgba(34, 197, 94, 0.4); }
  .upload-panel.error { border-color: rgba(255, 77, 109, 0.4); }
  .upload-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }
  .upload-title-wrap { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .upload-badge {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(184, 255, 60, 0.14);
    color: var(--accent);
    border: 1px solid rgba(184, 255, 60, 0.35);
    flex-shrink: 0;
  }
  .upload-badge.done { background: rgba(34, 197, 94, 0.14); color: #86efac; border-color: rgba(34, 197, 94, 0.35); }
  .upload-badge.error { background: rgba(255, 77, 109, 0.14); color: #ff8097; border-color: rgba(255, 77, 109, 0.35); }
  .upload-title { font-size: 13px; font-weight: 600; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .upload-bar-wrap { height: 8px; background: #09090b; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; }
  .upload-bar-fill { height: 100%; width: 0%; background: var(--accent); transition: width 0.2s ease; }
  .upload-bar-fill.done { background: var(--green); }
  .upload-bar-fill.error { background: var(--danger); }
  .upload-stats { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 16px; margin-top: 9px; font-size: 12px; color: var(--muted); }
  .upload-stats strong { color: var(--text); font-weight: 600; }
  .upload-queue { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }
  .upload-q-item { font-size: 11px; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); background: #0c0e13; max-width: 240px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .upload-q-item.uploading { border-color: rgba(184, 255, 60, 0.5); color: var(--accent); }
  .upload-q-item.done { border-color: rgba(34, 197, 94, 0.4); color: #86efac; }
  .upload-q-item.failed { border-color: rgba(255, 77, 109, 0.45); color: #ff8097; }
  .m-upload-progress { display: none; margin-top: 8px; }
  .m-upload-progress.show { display: block; }
  .m-upload-meta { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-top: 5px; }
  .modal-topbar {
    grid-column: 1 / -1;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border);
  }
  .back-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border-radius: 999px;
    padding: 7px 14px;
    font-weight: 600;
    background: #1a1d24;
  }
  .modal-top-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .best-time-pill {
    font-size: 12px;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: var(--blue);
  }
  .modal-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
  .modal-tab {
    border: 1px solid var(--border);
    background: #0c0e13;
    color: var(--muted);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
  }
  .modal-tab.active {
    background: rgba(184, 255, 60, 0.12);
    border-color: rgba(184, 255, 60, 0.45);
    color: var(--accent);
    font-weight: 600;
  }
  .viral-input {
    width: 100%;
    background: #09090b;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    color: var(--text);
    font-family: inherit;
    font-size: 12px;
    line-height: 1.45;
    outline: none;
    resize: vertical;
  }
  .viral-input:focus { border-color: rgba(184, 255, 60, 0.5); }
  .cover-panel { border: 1px solid var(--border); border-radius: 12px; padding: 14px; margin-bottom: 14px; background: #0c0e13; }
  .cover-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
  .cover-head h4 { margin: 0; font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
  .cover-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .cover-card {
    border: 2px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    background: #09090b;
    cursor: pointer;
    transition: border-color 0.15s ease;
  }
  .cover-card:hover { border-color: var(--border-hover); }
  .cover-card.selected { border-color: var(--accent); }
  .cover-card img { width: 100%; aspect-ratio: 9/16; object-fit: cover; display: block; }
  .cover-foot { display: flex; align-items: center; justify-content: space-between; padding: 6px 8px; font-size: 11px; color: var(--muted); }
  .cover-card.selected .cover-foot { color: var(--accent); font-weight: 600; }
  .uploaded-section { margin-top: 34px; padding-top: 24px; border-top: 1px solid var(--border); }
  .section-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 16px; }
  .section-title { display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
  .section-count { font-size: 11px; font-weight: 600; padding: 3px 10px; border-radius: 999px; background: rgba(34, 197, 94, 0.14); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.35); }
  .uploaded-list { display: flex; flex-direction: column; gap: 14px; }
  .uploaded-card {
    background: var(--card);
    border: 1px solid rgba(34, 197, 94, 0.25);
    border-radius: 14px;
    padding: 16px 18px;
    display: grid;
    grid-template-columns: 1fr 340px;
    gap: 18px;
    align-items: center;
  }
  .uploaded-card-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }
  .uploaded-card-title { font-size: 15px; font-weight: 600; color: var(--text); margin-bottom: 6px; line-height: 1.35; }
  .uploaded-card-sub { font-size: 12px; color: var(--muted); margin-bottom: 12px; }
  .uploaded-card-actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .cover-empty-box {
    border: 1px dashed var(--border-hover);
    border-radius: 10px;
    padding: 18px 14px;
    text-align: center;
    font-size: 12px;
    color: var(--muted);
    background: #0c0e13;
  }
  @media (max-width: 900px) { .meter-bar, .insight-row { grid-template-columns: 1fr; } .modal-card { grid-template-columns: 1fr; } .uploaded-card { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="brand-mark">
      <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true">
        <polygon points="3,2 10,6 3,10" fill="currentColor" />
      </svg>
    </span>
    <div>
      GTA 6 <span>AI CLIPPER</span>
      <small class="brand-sub">Code &amp; Design by <b>Jainil Patel</b></small>
    </div>
  </div>
  <div class="lamps">
    <div class="lamp"><span id="lamp-obs" class="dot"></span>OBS</div>
    <div class="lamp"><span id="lamp-mic" class="dot"></span>Mic</div>
    <div class="lamp"><span id="lamp-chat" class="dot"></span>Chat</div>
    <div class="lamp"><span id="lamp-rb" class="dot"></span>Replay Buffer</div>
  </div>
  <div class="actions">
    <button class="primary" onclick="clipNow()">Clip It Now (50s)</button>
  </div>
</header>

<main>
  <div class="meter-bar">
    <div class="panel">
      <h3>Live Hype Meter - Voice (<span id="mic-db">-90</span> dB | Clip Line: <span id="thresh-db">-11</span> dB)</h3>
      <div class="bar-wrap">
        <div id="mic-fill" class="bar-fill"></div>
        <div id="mic-thresh" class="thresh-line" style="left:80%"></div>
      </div>
      <div style="margin-top:8px;font-size:12px;color:var(--muted)">
        Chat speed: <strong id="chat-rate">0</strong> msgs/10s (normal: <span id="chat-norm">0</span>) &middot; Status: <span id="activity-txt">Watching</span>
      </div>
    </div>
    <div class="panel" style="grid-column: span 2;">
      <h3>Test on Old Stream (File Path or YouTube URL)</h3>
      <div class="vod-row">
        <input id="vod-input" placeholder="D:\\videos\\old_stream.mkv or https://youtube.com/watch?v=..." />
        <button onclick="processVod()">Run Clipper</button>
      </div>
      <div class="hint">Clip count is automatic (about one clip every 4 minutes, min 4, max 60). Ranks are earned: only the best ~20% of a batch keep an 8+/10, and clips older than 7 days auto-delete.</div>
    </div>
  </div>

  <div class="insight-row">
    <div class="panel">
      <h3>Live Trend Pulse <span id="trend-age" style="text-transform:none;letter-spacing:0;"></span></h3>
      <div id="trend-body" class="trend-list">Loading trend research...</div>
      <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--border)">
        <h3 style="margin:0 0 6px">SEO Tags From High-View Videos <span id="seo-age" style="text-transform:none;letter-spacing:0;"></span></h3>
        <div id="seo-body" class="trend-list">Loading learned SEO tags...</div>
      </div>
      <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap;">
        <button onclick="refreshTrends()">Refresh Trends</button>
        <button onclick="refreshSeo()">Refresh SEO Tags</button>
        <button class="green" onclick="autoUploadTop()">Auto-Upload Top 10</button>
        <a href="/uploads.md" target="_blank" rel="noopener"><button type="button">Uploaded List (MD)</button></a>
      </div>
    </div>
    <div class="panel">
      <h3>Viral Memory</h3>
      <div id="memory-body" class="trend-list">Loading memory...</div>
      <button style="margin-top:10px" onclick="openMemory()">View Lessons</button>
      <div id="storage-line" class="rank-line" style="margin-top:10px;"></div>
    </div>
  </div>

  <div id="upload-progress-panel" class="upload-panel">
    <div class="upload-head">
      <div class="upload-title-wrap">
        <span id="up-badge" class="upload-badge">Uploading</span>
        <span id="up-title" class="upload-title">Preparing upload...</span>
      </div>
      <button id="up-dismiss" type="button" onclick="dismissUploadProgress()" style="display:none;padding:4px 10px;font-size:11px;">Dismiss</button>
    </div>
    <div class="upload-bar-wrap"><div id="up-bar" class="upload-bar-fill"></div></div>
    <div class="upload-stats">
      <span id="up-clips"><strong>0 / 0</strong> clips</span>
      <span id="up-bytes"><strong>0%</strong> (0 / 0 MB)</span>
      <span id="up-eta">Calculating ETA...</span>
    </div>
    <div id="up-queue" class="upload-queue" style="display:none;"></div>
  </div>

  <div id="obs-quality-banner" style="display:none;align-items:center;gap:12px;flex-wrap:wrap;border:1px solid #f59e0b;background:rgba(245,158,11,.08);color:#fbbf24;border-radius:10px;padding:10px 14px;margin:0 0 14px;font-size:12px;line-height:1.55;">
    <strong>Facecam quality:</strong>
    <span id="obs-quality-note" style="flex:1 1 320px;color:#fde68a;"></span>
    <button id="obs-quality-fix" type="button" class="primary" onclick="fixObsResolution()" style="padding:6px 12px;font-size:12px;">Boost OBS to 1080p</button>
  </div>
  <div id="filters" class="chips"></div>
  <div id="clips-grid" class="grid"></div>

  <section id="uploaded-section" class="uploaded-section">
    <div class="section-head">
      <div class="section-title">
        <span>Uploaded to YouTube &amp; Viral Covers</span>
        <span id="uploaded-count-pill" class="section-count">0 uploaded</span>
      </div>
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <span id="analytics-sync-note" class="hint" style="margin:0;">View your uploaded Shorts, pick 1 of 3 covers, and sync YouTube stats.</span>
        <button type="button" onclick="syncAnalytics(this)">Sync YouTube Stats</button>
      </div>
    </div>
    <div id="uploaded-list" class="uploaded-list"></div>
  </section>

  <footer class="site-footer">
    <div class="credit">Built with <span class="heart">&#10084;</span> &middot; Code &amp; Design by <strong>Jainil Patel</strong></div>
    <div class="foot-meta">GTA 6 AI Clipper &middot; Local review dashboard</div>
  </footer>
</main>
<div id="modal" class="modal" onclick="if(event.target===this)closeModal()">
  <div class="modal-card">
    <div class="modal-topbar">
      <button type="button" class="back-btn" onclick="closeModal()">&larr; Back to All Clips</button>
      <div class="modal-top-meta">
        <span id="m-part-pill" class="part-tag" style="display:none"></span>
        <span id="m-best-time-pill" class="best-time-pill">Best time: 6:30 PM – 8:30 PM IST</span>
        <span id="m-score-pill" class="rank-chip good">-/10</span>
      </div>
    </div>
    <div>
      <video id="m-video" controls playsinline></video>
      <div id="m-uploaded" class="uploaded-banner"></div>
      <div style="margin-top:10px;">
        <button id="m-force-viral-btn" type="button" class="primary" onclick="forceViral()" style="width:100%;padding:11px;font-size:13px;font-weight:700;">Go Viral - Generate SEO + Captions + Hashtags</button>
      </div>
      <div style="display:flex;gap:8px;margin-top:10px;flex-wrap:wrap;">
        <button onclick="setTrimStart()">Start Here</button>
        <button onclick="setTrimEnd()">End Here</button>
        <a id="m-download" download style="margin-left:auto"><button type="button">Export MP4</button></a>
      </div>
      <div id="m-upload-status" style="margin-top:10px;font-size:12px;color:var(--accent);"></div>
      <div id="m-upload-progress" class="m-upload-progress">
        <div class="upload-bar-wrap"><div id="m-up-bar" class="upload-bar-fill"></div></div>
        <div class="m-upload-meta">
          <span id="m-up-bytes">0% (0 / 0 MB)</span>
          <span id="m-up-eta">Estimating time...</span>
        </div>
      </div>

      <div class="preview-panel">
        <div class="preview-title">Final Short Preview <span id="preview-note"></span></div>
        <div class="preview-stage"><canvas id="layout-preview" width="270" height="480"></canvas></div>
        <div class="preview-legend">This is the real 1080x1920 stack: <b>gameplay on top</b>, <b>facecam below</b>. Drag the green box or change face zoom and this preview updates instantly.</div>
      </div>
    </div>
    <div>
      <div class="modal-tabs">
        <button type="button" class="modal-tab active" data-tab="all" onclick="setModalTab('all')">All Sections</button>
        <button type="button" class="modal-tab" data-tab="viral" onclick="setModalTab('viral')">Viral Pack &amp; Covers</button>
        <button type="button" class="modal-tab" data-tab="crop" onclick="setModalTab('crop')">Crop &amp; Look</button>
        <button type="button" class="modal-tab" data-tab="captions" onclick="setModalTab('captions')">Captions &amp; Rank</button>
      </div>

      <div class="m-sec" data-sec="viral">
        <div class="field"><label>Title &amp; Hashtags</label><input id="m-title" readonly /></div>
      </div>

      <div class="m-sec" data-sec="crop">
        <div class="row-2">
          <div class="field"><label>Trim Start (s)</label><input id="m-tstart" type="number" step="0.1" /></div>
          <div class="field"><label>Trim End (s)</label><input id="m-tend" type="number" step="0.1" /></div>
        </div>
      </div>

      <div class="m-sec" data-sec="captions">
        <div class="row-2">
          <div class="field"><label>Clip Type</label><select id="m-category"></select></div>
          <div class="field"><label>&nbsp;</label><button type="button" onclick="classifyNow()">Auto-classify Captions</button></div>
        </div>
        <div id="m-rank" class="rank-box"></div>
      </div>

      <div class="m-sec" data-sec="viral">
        <div id="m-viral" class="viral-panel locked"><h4>Viral Pack</h4></div>
        <div id="m-covers-panel" class="cover-panel">
          <div class="cover-head">
            <h4>Viral Cover Images (Pick 1 of 3)</h4>
            <div style="display:flex;gap:8px;align-items:center;">
              <a id="m-cover-download" download style="display:none;"><button type="button" style="padding:5px 10px;font-size:11px;">Download Cover</button></a>
              <button type="button" id="m-apply-thumb" onclick="applyThumbnailNow()" style="display:none;padding:5px 10px;font-size:11px;">Set as Shorts cover</button>
              <button type="button" id="m-gen-covers-btn" onclick="generateCovers()" style="padding:5px 12px;font-size:12px;">Generate 3 Covers</button>
            </div>
          </div>
          <div id="m-covers-grid" class="cover-grid"></div>
        </div>
      </div>

      <div class="m-sec" data-sec="crop">
        <div class="field"><label>Look Preset</label><select id="m-look"></select></div>
        <div class="field"><label>0-2s Hook Overlay (top banner)</label><input id="m-hook" placeholder="WAIT FOR THE ENDING" maxlength="36" /></div>

      <div class="field">
        <label>Facecam (Green) & Gameplay Area (Blue) - drag boxes or corners</label>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <button type="button" onclick="fcPreset(0.805,0.135,0.175,0.185)">Face: Top-Right</button>
          <button type="button" onclick="fcPreset(0.02,0.11,0.19,0.22)">Face: Top-Left</button>
          <button type="button" onclick="fcPreset(0.73,0.66,0.25,0.31)">Face: Bottom-Right</button>
          <button type="button" onclick="fcPreset(0.02,0.66,0.25,0.31)">Face: Bottom-Left</button>
          <button type="button" class="green" onclick="autoFace()">Auto Detect Face</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <button type="button" onclick="gpPreset(0.22,0.0,0.56,1.0)">Game: Center</button>
          <button type="button" onclick="gpPreset(0.0,0.0,0.60,1.0)">Game: Left</button>
          <button type="button" onclick="gpPreset(0.40,0.0,0.60,1.0)">Game: Right</button>
          <button type="button" onclick="gpPreset(0.0,0.0,1.0,1.0)">Game: Full</button>
        </div>
        <div id="fc-wrap" style="position:relative;width:100%;aspect-ratio:16/9;background:#000;border-radius:8px;overflow:hidden;margin-bottom:6px;cursor:crosshair;">
          <img id="fc-img" style="width:100%;height:100%;object-fit:fill;display:block;" />
          <div id="gp-box" style="position:absolute;border:2px solid #38bdf8;background:rgba(56,189,248,0.12);left:22%;top:0;width:56%;height:100%;z-index:2;" onpointerdown="boxStartDrag(event,'gp','move')">
            <span class="fc-handle nw" data-dir="nw" onpointerdown="boxStartDrag(event,'gp','nw')"></span>
            <span class="fc-handle n" data-dir="n" onpointerdown="boxStartDrag(event,'gp','n')"></span>
            <span class="fc-handle ne" data-dir="ne" onpointerdown="boxStartDrag(event,'gp','ne')"></span>
            <span class="fc-handle e" data-dir="e" onpointerdown="boxStartDrag(event,'gp','e')"></span>
            <span class="fc-handle se" data-dir="se" onpointerdown="boxStartDrag(event,'gp','se')"></span>
            <span class="fc-handle s" data-dir="s" onpointerdown="boxStartDrag(event,'gp','s')"></span>
            <span class="fc-handle sw" data-dir="sw" onpointerdown="boxStartDrag(event,'gp','sw')"></span>
            <span class="fc-handle w" data-dir="w" onpointerdown="boxStartDrag(event,'gp','w')"></span>
          </div>
          <div id="fc-box" style="position:absolute;border:2px solid #b8ff3c;background:rgba(184,255,60,0.18);left:0;top:0;width:19%;height:22%;z-index:3;" onpointerdown="boxStartDrag(event,'fc','move')">
            <span class="fc-handle nw" data-dir="nw" onpointerdown="boxStartDrag(event,'fc','nw')"></span>
            <span class="fc-handle n" data-dir="n" onpointerdown="boxStartDrag(event,'fc','n')"></span>
            <span class="fc-handle ne" data-dir="ne" onpointerdown="boxStartDrag(event,'fc','ne')"></span>
            <span class="fc-handle e" data-dir="e" onpointerdown="boxStartDrag(event,'fc','e')"></span>
            <span class="fc-handle se" data-dir="se" onpointerdown="boxStartDrag(event,'fc','se')"></span>
            <span class="fc-handle s" data-dir="s" onpointerdown="boxStartDrag(event,'fc','s')"></span>
            <span class="fc-handle sw" data-dir="sw" onpointerdown="boxStartDrag(event,'fc','sw')"></span>
            <span class="fc-handle w" data-dir="w" onpointerdown="boxStartDrag(event,'fc','w')"></span>
          </div>
        </div>
        <div class="fc-grid">
          <input id="fc-x" type="number" min="0" max="95" step="1" title="Face X%" oninput="drawFcBox()" />
          <input id="fc-y" type="number" min="0" max="95" step="1" title="Face Y%" oninput="drawFcBox()" />
          <input id="fc-w" type="number" min="5" max="95" step="1" title="Face W%" oninput="drawFcBox()" />
          <input id="fc-h" type="number" min="5" max="95" step="1" title="Face H%" oninput="drawFcBox()" />
        </div>
        <div class="fc-grid" style="margin-top:4px;">
          <input id="gp-x" type="number" min="0" max="95" step="1" title="Game X%" oninput="drawGpBox()" />
          <input id="gp-y" type="number" min="0" max="95" step="1" title="Game Y%" oninput="drawGpBox()" />
          <input id="gp-w" type="number" min="5" max="100" step="1" title="Game W%" oninput="drawGpBox()" />
          <input id="gp-h" type="number" min="5" max="100" step="1" title="Game H%" oninput="drawGpBox()" />
        </div>
        <label style="margin-top:8px;">Face zoom <strong id="fc-zoom-val">1.00x</strong></label>
        <input id="fc-zoom" type="range" min="1" max="2.5" step="0.05" value="1" oninput="document.getElementById('fc-zoom-val').textContent=parseFloat(this.value).toFixed(2)+'x';drawPreview();" />
        <label style="display:flex;align-items:center;gap:6px;margin-top:6px;font-size:12px;color:var(--muted);">
          <input id="fc-save-def" type="checkbox" style="width:auto;" checked /> Save this facecam position for future VOD clips
        </label>
        <label style="display:flex;align-items:center;gap:6px;margin-top:4px;font-size:12px;color:var(--muted);">
          <input id="gp-save-def" type="checkbox" style="width:auto;" /> Save this gameplay area for future VOD clips
        </label>
        <div class="teaser-card">
          <div class="teaser-head">
            <label><input id="m-teaser" type="checkbox" style="width:auto;" onchange="updateTeaserUI()" /> Cold-open teaser (best beat at 0:00)</label>
            <span id="m-teaser-badge" class="teaser-badge">OFF</span>
          </div>
          <div class="teaser-grid">
            <div class="field" style="margin:0;">
              <label style="font-size:10px;">Mode</label>
              <select id="m-teaser-mode" onchange="updateTeaserUI()">
                <option value="move">Move beat to start (no repeat)</option>
                <option value="duplicate">Duplicate beat at start</option>
              </select>
            </div>
            <div class="field" style="margin:0;">
              <label style="font-size:10px;">Beat source</label>
              <select id="m-teaser-source" onchange="updateTeaserUI()">
                <option value="auto">Auto detect (audio)</option>
                <option value="manual">Manual seconds</option>
              </select>
            </div>
          </div>
          <div id="m-teaser-manual" class="teaser-grid" style="display:none;">
            <div class="field" style="margin:0;">
              <label style="font-size:10px;">Start in clip (s)</label>
              <input id="m-teaser-start" type="number" min="0" step="0.1" oninput="updateTeaserUI()" />
            </div>
            <div class="field" style="margin:0;">
              <label style="font-size:10px;">End in clip (s)</label>
              <input id="m-teaser-end" type="number" min="0" step="0.1" oninput="updateTeaserUI()" />
            </div>
          </div>
          <div id="m-teaser-summary" class="teaser-summary">Teaser: auto picks the loudest ~2.5s beat.</div>
        </div>
        <label style="display:flex;align-items:center;gap:6px;margin-top:4px;font-size:12px;color:var(--muted);">
          <input id="m-loop" type="checkbox" style="width:auto;" checked /> Seamless loop trim &amp; audio fade
        </label>
      </div>
      </div>

      <div class="m-sec" data-sec="captions">
        <div class="field"><label>Captions (JSON words)</label><textarea id="m-caps" rows="5"></textarea></div>

        <div class="field">
          <label>Viral feedback - this is saved into the memory file</label>
          <input id="m-feedback-note" placeholder="Why did it work or flop?" />
          <div style="display:flex;gap:8px;margin-top:6px;">
            <button type="button" class="green" onclick="sendFeedback('viral')">Went Viral</button>
            <button type="button" class="danger" onclick="sendFeedback('flop')">Flopped</button>
          </div>
        </div>
      </div>

      <div style="display:flex;flex-wrap:wrap;gap:8px;">
        <button class="primary" onclick="rerender()">Re-render</button>
        <button onclick="reanalyze()">Re-analyze Rank</button>
        <button onclick="copyMeta()">Copy Title + Tags</button>
        <button id="m-upload-btn" onclick="uploadNow()">Upload to YouTube (Private)</button>
        <button onclick="setApprove(true)">Approve</button>
        <button class="danger" onclick="setApprove(false)">Reject</button>
        <button class="danger" onclick="deleteClip()">Delete Clip</button>
        <button onclick="closeModal()" style="margin-left:auto">Close</button>
      </div>
    </div>
  </div>
</div>

<div id="memory-modal" class="modal" onclick="if(event.target===this)closeMemory()">
  <div class="modal-card" style="grid-template-columns:1fr;max-width:760px;">
    <div>
      <h3 style="margin-top:0;color:var(--accent)">Viral Memory Lessons</h3>
      <div id="memory-lessons" class="trend-list"></div>
      <button onclick="closeMemory()" style="margin-top:12px">Close</button>
    </div>
  </div>
</div>

<script>
let currentClip = null;
let looks = [];
let categories = [];
let allClips = [];
let activeFilter = 'all';
let packData = {};
let selectMode = false;
const selectedClips = new Set();

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}

async function fixObsResolution() {
  const btn = document.getElementById('obs-quality-fix');
  const note = document.getElementById('obs-quality-note');
  const banner = document.getElementById('obs-quality-banner');
  if (btn) { btn.disabled = true; btn.textContent = 'Updating OBS...'; }
  try {
    const r = await fetch('/api/obs/fix-resolution', {method: 'POST'});
    const d = await r.json();
    if (d.ok) {
      if (note) note.textContent = 'OBS now captures at ' + d.output + '. New clips will be sharp.';
      if (btn) { btn.textContent = 'Done'; }
      setTimeout(() => { if (banner) banner.style.display = 'none'; }, 6000);
      await fetchStatus();
      return;
    }
    if (note) note.textContent = d.error || 'Could not update OBS.';
  } catch (e) {
    if (note) note.textContent = 'Could not update OBS: ' + e;
  }
  if (btn) { btn.disabled = false; btn.textContent = 'Boost OBS to 1080p'; }
}

async function fetchStatus() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    document.getElementById('lamp-obs').classList.toggle('on', s.obs_connected);
    document.getElementById('lamp-mic').classList.toggle('on', s.mic_found);
    document.getElementById('lamp-chat').classList.toggle('on', s.chat_connected);
    document.getElementById('lamp-rb').classList.toggle('on', s.replay_buffer_active);
    document.getElementById('mic-db').textContent = s.mic_db.toFixed(1);
    document.getElementById('thresh-db').textContent = s.shout_threshold_db.toFixed(1);
    const pct = Math.max(0, Math.min(100, ((s.mic_db + 60) / 60) * 100));
    const tpct = Math.max(0, Math.min(100, ((s.shout_threshold_db + 60) / 60) * 100));
    document.getElementById('mic-fill').style.width = pct + '%';
    document.getElementById('mic-thresh').style.left = tpct + '%';
    document.getElementById('chat-rate').textContent = s.chat_rate;
    document.getElementById('chat-norm').textContent = s.chat_normal.toFixed(1);
    document.getElementById('activity-txt').textContent = s.activity || 'Watching';
    const qBanner = document.getElementById('obs-quality-banner');
    const qNote = document.getElementById('obs-quality-note');
    if (qBanner && qNote) {
      if (s.obs_resolution_mismatch) {
        qBanner.style.display = 'flex';
        qNote.textContent = `OBS is capturing at ${s.obs_output_resolution} while your canvas is ${s.obs_base_resolution}, so the facecam gets upscaled and looks soft. New clips stay sharp only when both match.`;
      } else {
        qBanner.style.display = 'none';
      }
    }
  } catch (e) {}
}

let clipsSignature = '';

function clipSignature(clips) {
  return clips.map(c => [
    c.id, c.status, c.score, c.category, c.youtube_status, c.youtube_video_id,
    c.title, c.part_key, c.updated_at, c.output_path ? 1 : 0,
    Array.isArray(c.covers) ? c.covers.length : 0, c.selected_cover || 0
  ].join('~')).join('|');
}

async function fetchClips() {
  try {
    const r = await fetch('/api/clips');
    const clips = await r.json();
    const sig = clipSignature(clips);
    allClips = clips;
    // Rebuild the grid only when clip data actually changed. Re-creating the
    // <video> tiles on every 3s poll made the thumbnails flash in and out.
    if (sig !== clipsSignature) {
      clipsSignature = sig;
      renderFilters();
      renderGrid();
      renderUploadedSection();
    }
    if (currentClip) {
      const fresh = allClips.find(x => x.id === currentClip.id);
      if (fresh && document.getElementById('modal').classList.contains('open')) {
        currentClip = fresh;
      }
    }
  } catch (e) {}
}

function renderUploadedSection() {
  const list = document.getElementById('uploaded-list');
  const countEl = document.getElementById('uploaded-count-pill');
  if (!list) return;
  const uploadedClips = allClips.filter(c => c.youtube_status === 'uploaded' || !!c.youtube_video_id);
  if (countEl) countEl.textContent = `${uploadedClips.length} uploaded`;
  if (!uploadedClips.length) {
    list.innerHTML = '<div class="panel" style="color:var(--muted);font-size:13px;">No clips uploaded to YouTube yet.</div>';
    return;
  }
  list.innerHTML = uploadedClips.map(c => {
    const vidUrl = c.youtube_video_id ? `https://youtu.be/${esc(c.youtube_video_id)}` : '';
    const thumbStatus = String(c.thumbnail_status || '');
    const thumbNote = thumbStatus.startsWith('error:')
      ? `<div class="rank-line" style="margin-top:6px;color:var(--warn);">Cover not applied: ${esc(thumbStatus.slice(7))}</div>`
      : (thumbStatus === 'ok' ? '<div class="rank-line" style="margin-top:6px;color:var(--green);">Cover synced to this Short.</div>' : '');
    const cat = c.category_label || c.category || 'Other';
    const good = (c.score || 0) >= 8 ? 'good' : '';
    const covers = Array.isArray(c.covers) ? c.covers : [];
    const selIdx = Number(c.selected_cover || 1);
    const upTime = c.uploaded_at ? `Uploaded ${esc(c.uploaded_at)}` : 'Uploaded to YouTube';
    const hasStats = c.yt_views !== undefined && c.yt_views !== null;
    const statsHtml = hasStats
      ? `<span class="rank-chip good">${Number(c.yt_views || 0).toLocaleString()} views</span>` +
        `<span class="rank-chip">${Number(c.yt_likes || 0).toLocaleString()} likes</span>` +
        `<span class="rank-chip">${Number(c.yt_comments || 0).toLocaleString()} comments</span>`
      : '';

    let coversHtml = '';
    if (covers.length) {
      coversHtml = `<div class="cover-grid">${covers.map(cv => {
        const isSel = Number(cv.index) === selIdx;
        return `<div class="cover-card ${isSel ? 'selected' : ''}" onclick="selectCoverFor('${esc(c.id)}', ${Number(cv.index)})">
          <img src="${esc(cv.url)}" alt="${esc(cv.style)}" loading="lazy" />
          <div class="cover-foot">
            <span>${esc(cv.style)}</span>
            <a href="${esc(cv.url)}" download onclick="event.stopPropagation()" style="color:inherit;text-decoration:none;" title="Download cover">${isSel ? 'Selected' : 'Pick'} &darr;</a>
          </div>
        </div>`;
      }).join('')}</div>`;
    } else {
      coversHtml = `<div class="cover-empty-box">
        <div style="margin-bottom:8px;">No cover images generated for this clip yet.</div>
        <button type="button" onclick="generateCoversFor('${esc(c.id)}', this)">Generate 3 Covers</button>
      </div>`;
    }

    return `<div class="uploaded-card">
      <div>
        <div class="uploaded-card-meta">
          <span class="yt-pill uploaded" style="position:static;">UPLOADED</span>
          <span class="rank-chip ${good}">${c.score || '-'}/10</span>
          <span class="cat-badge">${esc(cat)}</span>
          ${c.part_label ? ('<span class="part-tag ' + (c.part_key === 'manual' ? 'manual' : '') + '">' + esc(c.part_label) + '</span>') : ''}
          ${statsHtml}
        </div>
        <div class="uploaded-card-title">${esc(c.title || c.id)}</div>
        <div class="uploaded-card-sub">${upTime} &middot; Best time: ${esc(bestTimeText(c))}</div>
        ${thumbNote}
        <div class="uploaded-card-actions">
          ${vidUrl ? `<a href="${vidUrl}" target="_blank" rel="noopener"><button type="button" class="green">Watch on YouTube &nearr;</button></a>` : ''}
          <button type="button" onclick="openClip('${esc(c.id)}')">Open Review</button>
          <button type="button" onclick="generateCoversFor('${esc(c.id)}', this)">${covers.length ? 'Regenerate 3 Covers' : 'Generate 3 Covers'}</button>
          ${vidUrl ? `<button type="button" onclick="applyThumbnailFor('${esc(c.id)}', this)">${thumbStatus === 'ok' ? 'Cover synced' : 'Set as Shorts cover'}</button>` : ''}
        </div>
      </div>
      <div>${coversHtml}</div>
    </div>`;
  }).join('');
}

async function generateCoversFor(clipId, btn) {
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Generating...';
  }
  try {
    const r = await fetch(`/api/clips/${clipId}/generate-covers`, {method: 'POST'});
    const d = await r.json();
    if (!d.ok) {
      alert(d.error || 'Could not generate covers.');
    }
    await fetchClips();
  } catch (e) {
    alert('Cover generation failed: ' + e);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function selectCoverFor(clipId, idx) {
  try {
    const r = await fetch(`/api/clips/${clipId}/select-cover`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({index: idx})
    });
    const d = await r.json();
    if (d.ok) await fetchClips();
  } catch (e) {}
}

async function syncAnalytics(btn) {
  const note = document.getElementById('analytics-sync-note');
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Syncing...';
  }
  if (note) note.textContent = 'Fetching live views, likes, and comments from YouTube...';
  try {
    const r = await fetch('/api/analytics/sync', {method: 'POST'});
    const d = await r.json();
    if (d.ok) {
      const learned = (d.learned_viral || 0) + (d.learned_flop || 0);
      if (note) {
        note.textContent = `Synced ${d.updated || 0} video(s)` + (learned ? ` · learned ${learned} new lesson(s)` : '');
      }
      await fetchClips();
      await loadMemory();
    } else {
      if (note) note.textContent = d.error || 'Sync failed.';
      alert(d.error || 'Analytics sync failed.');
    }
  } catch (e) {
    if (note) note.textContent = 'Sync failed: ' + e;
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Sync YouTube Stats';
    }
  }
}

function setFilter(id) {
  activeFilter = id;
  renderFilters();
  renderGrid();
}

function filteredClips() {
  return allClips.filter(c => {
    if (activeFilter === 'all') return true;
    if (activeFilter === 'uploaded') return c.youtube_status === 'uploaded' || !!c.youtube_video_id;
    if (activeFilter === 'failed') return c.status === 'failed';
    if (String(activeFilter).startsWith('part_')) return (c.part_key || '') === activeFilter;
    return (c.category || 'other') === activeFilter;
  });
}

function renderFilters() {
  const counts = {};
  const parts = {};
  let uploadedCount = 0;
  let failedCount = 0;
  for (const c of allClips) {
    const cat = c.category || 'other';
    counts[cat] = (counts[cat] || 0) + 1;
    if (c.part_key && c.part_key !== 'manual') {
      if (!parts[c.part_key]) {
        parts[c.part_key] = {id: c.part_key, label: c.part_label || c.part_key, count: 0, idx: Number(c.part_index) || 0};
      }
      parts[c.part_key].count++;
    }
    if (c.youtube_status === 'uploaded' || !!c.youtube_video_id) uploadedCount++;
    if (c.status === 'failed') failedCount++;
  }
  const partItems = Object.values(parts)
    .sort((a, b) => a.idx - b.idx)
    .map(p => ({id: p.id, label: p.label, count: p.count}));
  const items = [{id: 'all', label: 'All clips', count: allClips.length}]
    .concat(partItems)
    .concat((categories || []).filter(c => counts[c.id]).map(c => ({id: c.id, label: c.label, count: counts[c.id]})))
    .concat([{id: 'uploaded', label: 'Uploaded only', count: uploadedCount}]);
  if (failedCount > 0) {
    items.push({id: 'failed', label: 'Failed', count: failedCount});
  }
  const chipsHtml = items.map(item =>
    `<button class="chip ${activeFilter === item.id ? 'active' : ''}" onclick="setFilter('${item.id}')">${esc(item.label)}<span class="chip-count">${item.count}</span></button>`
  ).join('');
  const eligibleCount = allClips.filter(teaserEligible).length;
  const teaserBtn = `<button type="button" onclick="applyTeaserBatch(this)" style="border-radius:999px;padding:6px 12px;font-size:12px;">Apply teaser to eligible clips (${eligibleCount}/${allClips.length})</button>`;
  const toolsHtml = failedCount > 0
    ? `<button type="button" onclick="retryAllFailed(this)" style="margin-left:auto;border-radius:999px;padding:6px 12px;font-size:12px;">Retry Failed (${failedCount})</button>` +
      `<button type="button" class="danger" onclick="clearFailed(this)" style="border-radius:999px;padding:6px 12px;font-size:12px;">Clear Failed</button>`
    : '';
  document.getElementById('filters').innerHTML = chipsHtml + teaserBtn + toolsHtml + renderSelectControls();
}

function renderSelectControls() {
  if (!selectMode) {
    return '<button type="button" class="chip" onclick="toggleSelectMode()" style="margin-left:auto;">Select clips</button>';
  }
  const vis = filteredClips();
  const allSel = vis.length > 0 && vis.every(c => selectedClips.has(c.id));
  const n = selectedClips.size;
  return '<button type="button" class="chip" onclick="toggleSelectAllVisible()">' + (allSel ? 'Unselect all' : 'Select all') + ' (' + vis.length + ')</button>'
    + '<button type="button" class="chip" onclick="clearClipSelection()" ' + (n ? '' : 'disabled') + '>Clear</button>'
    + '<button type="button" class="danger" onclick="deleteSelectedClips(this)" ' + (n ? '' : 'disabled') + ' style="border-radius:999px;padding:6px 12px;font-size:12px;">Delete ' + n + ' selected</button>'
    + '<button type="button" class="chip active" onclick="toggleSelectMode()" style="margin-left:auto;">Done</button>';
}

function renderGrid() {
  const clips = filteredClips();
  const grid = document.getElementById('clips-grid');
  if (!clips.length) {
    grid.innerHTML = '<div style="color:var(--muted);font-size:13px;padding:20px 0">No clips in this filter yet.</div>';
    return;
  }
  grid.innerHTML = clips.map(c => {
    const uploaded = c.youtube_status === 'uploaded' || !!c.youtube_video_id;
    const good = c.score >= 8 ? 'good' : '';
    const status = uploaded ? 'UPLOADED' : (c.status || 'queued').toUpperCase();
    const isFailed = !uploaded && c.status === 'failed';
    const vid = c.output_path
      ? `<video src="/media/${esc(c.id)}.mp4" muted preload="metadata"></video>`
      : isFailed
        ? `<div style="padding:14px;text-align:center;">
            <div style="color:#ff8097;font-weight:700;font-size:12px;margin-bottom:6px;">FAILED</div>
            <div style="color:var(--muted);font-size:11px;line-height:1.4;margin-bottom:10px;max-height:70px;overflow:hidden;">${esc(c.error || 'Interrupted or render failed')}</div>
            <div style="display:flex;gap:6px;justify-content:center;">
              <button type="button" onclick="retryClip('${esc(c.id)}', event)" style="padding:4px 10px;font-size:11px;">Retry</button>
              <button type="button" class="danger" onclick="removeDeadClip('${esc(c.id)}', event)" style="padding:4px 10px;font-size:11px;">Remove</button>
            </div>
          </div>`
        : `<div style="color:var(--muted);font-size:12px">${esc(status)}</div>`;
    const cat = c.category_label || c.category || 'Other';
    const durSec = (c.trim_end && c.trim_end > (c.trim_start || 0)) ? Math.round(c.trim_end - (c.trim_start || 0)) : 0;
    const durTag = durSec ? `${durSec}s${c.length_style ? ' · ' + c.length_style : ''}` : (c.mood || c.look || '');
    const isSelected = selectedClips.has(c.id);
    const tileClass = ('tile ' + (uploaded ? 'uploaded ' : '') + (selectMode ? 'selecting ' : '') + (isSelected ? 'selected' : '')).trim();
    const tileClick = selectMode ? ("toggleClipSelect('" + esc(c.id) + "')") : ("openClip('" + esc(c.id) + "')");
    return `<div class="${tileClass}" onclick="${tileClick}">
      <div class="tile-thumb">
        ${vid}
        ${selectMode ? ('<div class="tile-check">' + (isSelected ? '&#10003;' : '') + '</div>') : ''}
        <div class="yt-pill ${uploaded ? 'uploaded' : ''}">${uploaded ? 'UPLOADED' : esc(status)}</div>
        ${c.part_label ? ('<div class="part-pill ' + (c.part_key === 'manual' ? 'manual' : '') + '">' + esc(c.part_label) + '</div>') : ''}
        <div class="score-badge ${good}">${c.score || '-'}/10</div>
      </div>
      <div class="tile-body">
        <div class="tile-title">${esc(c.title || 'Processing clip...')}</div>
        <div class="tile-meta"><span class="cat-badge">${esc(cat)}</span><span>${esc(durTag)}</span>${c.teaser_enabled ? '<span class="teaser-mini">TEASER ' + esc(String(c.teaser_mode || 'move').toUpperCase()) + '</span>' : ''}</div>
      </div>
    </div>`;
  }).join('');
}

async function retryClip(clipId, ev) {
  if (ev) ev.stopPropagation();
  try {
    const r = await fetch(`/api/clips/${clipId}/retry`, {method: 'POST'});
    const d = await r.json();
    if (!d.ok) alert(d.error || 'Could not retry clip.');
    await fetchClips();
  } catch (e) {
    alert('Retry failed: ' + e);
  }
}

async function removeDeadClip(clipId, ev) {
  if (ev) ev.stopPropagation();
  try {
    await fetch(`/api/clips/${clipId}/delete`, {method: 'POST'});
    await fetchClips();
  } catch (e) {}
}

async function retryAllFailed(btn) {
  if (btn) { btn.disabled = true; btn.textContent = 'Retrying...'; }
  try {
    const r = await fetch('/api/clips/retry-failed', {method: 'POST'});
    const d = await r.json();
    if (!d.ok) alert(d.error || 'Could not retry failed clips.');
    await fetchClips();
  } catch (e) {
    alert('Retry failed: ' + e);
  } finally {
    if (btn) { btn.disabled = false; }
  }
}

async function clearFailed(btn) {
  if (!confirm('Remove all failed clips that have no rendered video?')) return;
  if (btn) { btn.disabled = true; }
  try {
    await fetch('/api/clips/clear-failed', {method: 'POST'});
    if (activeFilter === 'failed') activeFilter = 'all';
    await fetchClips();
  } catch (e) {} finally {
    if (btn) { btn.disabled = false; }
  }
}

function toggleSelectMode() {
  selectMode = !selectMode;
  if (!selectMode) selectedClips.clear();
  renderFilters();
  renderGrid();
}

function toggleClipSelect(id) {
  if (selectedClips.has(id)) selectedClips.delete(id); else selectedClips.add(id);
  renderFilters();
  renderGrid();
}

function toggleSelectAllVisible() {
  const vis = filteredClips();
  const allSel = vis.length > 0 && vis.every(c => selectedClips.has(c.id));
  if (allSel) { vis.forEach(c => selectedClips.delete(c.id)); }
  else { vis.forEach(c => selectedClips.add(c.id)); }
  renderFilters();
  renderGrid();
}

function clearClipSelection() {
  selectedClips.clear();
  renderFilters();
  renderGrid();
}

async function deleteSelectedClips(btn) {
  const ids = Array.from(selectedClips);
  if (!ids.length) return;
  const uploaded = allClips.filter(c => selectedClips.has(c.id) && (c.youtube_status === 'uploaded' || !!c.youtube_video_id)).length;
  let msg = 'Delete ' + ids.length + ' clip(s)? This removes the clip record and all its local files.';
  if (uploaded) msg += '\\n\\n' + uploaded + ' of these are already on YouTube - the online video stays up, only the local copy is removed.';
  msg += '\\n\\nThis cannot be undone.';
  if (!confirm(msg)) return;
  if (btn) { btn.disabled = true; btn.textContent = 'Deleting...'; }
  try {
    const r = await fetch('/api/clips/delete-batch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ids})
    });
    const d = await r.json();
    if (!d.ok) { alert(d.error || 'Could not delete clips.'); }
    else { selectedClips.clear(); if (activeFilter === 'failed') activeFilter = 'all'; }
    await fetchClips();
  } catch (e) {
    alert('Delete failed: ' + e);
  } finally {
    if (btn) { btn.disabled = false; }
    renderFilters();
    renderGrid();
  }
}

function setModalTab(tab) {
  document.querySelectorAll('.modal-tab').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tab === tab);
  });
  document.querySelectorAll('#modal .m-sec').forEach(sec => {
    sec.style.display = (tab === 'all' || sec.dataset.sec === tab) ? '' : 'none';
  });
}

function bestTimeText(clip) {
  if (!clip) return '6:30 PM – 8:30 PM IST';
  const direct = clip.best_upload_time || (clip.viral_pack && clip.viral_pack.best_upload_time);
  if (direct) return direct;
  // Deterministic per-clip fallback: two clips never show the same slot.
  const key = String(clip.id || clip.title || 'clip');
  let h = 7;
  for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) >>> 0;
  const windows = [
    [19 * 60 + 30, 'prime-night entertainment scroll'],
    [17 * 60 + 30, 'evening gaming Shorts surge'],
    [12 * 60 + 30, 'lunch-break discovery peak'],
    [21 * 60 + 30, 'late-night binge window'],
    [8 * 60 + 15, 'morning commute scroll']
  ];
  if (String(clip.mood || '').toLowerCase() === 'shock') {
    windows.unshift(windows.splice(2, 1)[0]);
  }
  const win = windows[h % windows.length];
  const start = win[0] + (h % 100);
  const fmt = m => {
    const hh = Math.floor(m / 60) % 24;
    const mm = m % 60;
    const ap = hh < 12 ? 'AM' : 'PM';
    return String(hh % 12 || 12) + ':' + String(mm).padStart(2, '0') + ' ' + ap;
  };
  return fmt(start) + ' – ' + fmt(start + 25) + ' IST (' + win[1] + ')';
}

window.addEventListener('keydown', ev => {
  if (ev.key === 'Escape' && document.getElementById('modal').classList.contains('open')) {
    closeModal();
  }
});

async function openClip(id) {
  const clip = allClips.find(x => x.id === id);
  if (!clip) return;
  currentClip = clip;
  const uploaded = clip.youtube_status === 'uploaded' || !!clip.youtube_video_id;
  document.getElementById('m-best-time-pill').textContent = 'Best time: ' + bestTimeText(clip);
  const sp = document.getElementById('m-score-pill');
  const durSec = (clip.trim_end && clip.trim_end > (clip.trim_start || 0)) ? Math.round(clip.trim_end - (clip.trim_start || 0)) : 0;
  const durNote = durSec ? ` · ${durSec}s${clip.length_style ? ' (' + clip.length_style + ')' : ''}` : '';
  sp.textContent = `Score ${clip.score || 0}/10${durNote}`;
  sp.className = 'rank-chip ' + ((clip.score || 0) >= 8 ? 'good' : ((clip.score || 0) <= 4 ? 'bad' : ''));
  const partEl = document.getElementById('m-part-pill');
  if (partEl) {
    if (clip.part_label) {
      partEl.textContent = clip.part_label;
      partEl.className = 'part-tag' + (clip.part_key === 'manual' ? ' manual' : '');
      partEl.style.display = '';
    } else {
      partEl.style.display = 'none';
    }
  }
  setModalTab('all');
  document.getElementById('m-video').src = clip.output_path ? `/media/${clip.id}.mp4?t=${Date.now()}` : '';
  document.getElementById('m-download').href = `/media/${clip.id}.mp4`;
  document.getElementById('m-title').value = `${clip.title || ''} ${(clip.hashtags || []).join(' ')}`.trim();
  document.getElementById('m-tstart').value = clip.trim_start || 0;
  document.getElementById('m-tend').value = clip.trim_end || 0;
  document.getElementById('m-caps').value = JSON.stringify(clip.captions || [], null, 2);

  const catSel = document.getElementById('m-category');
  catSel.innerHTML = (categories || []).map(c =>
    `<option value="${c.id}" ${c.id === (clip.category || 'other') ? 'selected' : ''}>${esc(c.label)}</option>`
  ).join('');

  renderRank(clip);
  renderViral(clip);
  renderCovers(clip);

  const fc = clip.facecam || {x_pct: 0.805, y_pct: 0.135, w_pct: 0.175, h_pct: 0.185};
  setFc({
    x: (fc.x_pct ?? 0.805) * 100,
    y: (fc.y_pct ?? 0.135) * 100,
    w: (fc.w_pct ?? 0.175) * 100,
    h: (fc.h_pct ?? 0.185) * 100
  });
  const gp = clip.gameplay || {x_pct: 0.22, y_pct: 0.0, w_pct: 0.56, h_pct: 1.0};
  setGp({
    x: (gp.x_pct ?? 0.22) * 100,
    y: (gp.y_pct ?? 0.0) * 100,
    w: (gp.w_pct ?? 0.56) * 100,
    h: (gp.h_pct ?? 1.0) * 100
  });
  const zoom = clip.facecam_zoom || 1;
  document.getElementById('fc-zoom').value = zoom;
  document.getElementById('fc-zoom-val').textContent = parseFloat(zoom).toFixed(2) + 'x';
  const teaserEl = document.getElementById('m-teaser');
  if (teaserEl) teaserEl.checked = !!clip.teaser_enabled;
  const tModeEl = document.getElementById('m-teaser-mode');
  if (tModeEl) tModeEl.value = clip.teaser_mode === 'duplicate' ? 'duplicate' : 'move';
  const tSrcEl = document.getElementById('m-teaser-source');
  if (tSrcEl) tSrcEl.value = (clip.teaser_source === 'manual' || clip.teaser_source === 'fallback') ? 'manual' : 'auto';
  const tStartEl = document.getElementById('m-teaser-start');
  if (tStartEl) tStartEl.value = Number(clip.teaser_start || 0).toFixed(1);
  const tEndEl = document.getElementById('m-teaser-end');
  if (tEndEl) tEndEl.value = Number(clip.teaser_end || 0).toFixed(1);
  const tSumEl = document.getElementById('m-teaser-summary');
  if (tSumEl) {
    const tDur = (clip.trim_end && clip.trim_end > (clip.trim_start || 0)) ? (clip.trim_end - (clip.trim_start || 0)) : 0;
    if (clip.teaser_enabled && Number(clip.teaser_start || 0) > 0) {
      const conf = Math.round(Number(clip.teaser_confidence || 0) * 100);
      tSumEl.textContent = `Active: ${clip.teaser_mode || 'move'} at ${Number(clip.teaser_start).toFixed(1)}s-${Number(clip.teaser_end).toFixed(1)}s of a ${tDur.toFixed(0)}s clip (${clip.teaser_source || 'auto'}, ${conf}% confidence).`;
    } else {
      tSumEl.textContent = `Clip length ${tDur.toFixed(0)}s. Auto kicks in at 20s+. Pick Manual to type exact seconds.`;
    }
  }
  updateTeaserUI();
  const loopEl = document.getElementById('m-loop');
  if (loopEl) loopEl.checked = clip.seamless_loop !== false;
  const hookEl = document.getElementById('m-hook');
  if (hookEl) hookEl.value = clip.hook_text || (clip.viral_pack && clip.viral_pack.hook_text) || '';
  loadPreviewFrame(clip.id);

  const banner = document.getElementById('m-uploaded');
  if (uploaded) {
    banner.className = 'uploaded-banner show';
    banner.innerHTML = `ALREADY UPLOADED - <a style="color:#86efac" target="_blank" rel="noopener" href="https://youtu.be/${esc(clip.youtube_video_id)}">https://youtu.be/${esc(clip.youtube_video_id)}</a>`;
  } else {
    banner.className = 'uploaded-banner';
    banner.innerHTML = '';
  }
  const uploadBtn = document.getElementById('m-upload-btn');
  uploadBtn.disabled = uploaded;
  uploadBtn.textContent = uploaded ? 'Already Uploaded' : 'Upload to YouTube (Private)';

  const sel = document.getElementById('m-look');
  sel.innerHTML = looks.map(l => `<option value="${l.id}" ${l.id === clip.look ? 'selected' : ''}>${esc(l.name)}</option>`).join('');
  document.getElementById('m-upload-status').textContent = uploaded
    ? `Uploaded: https://youtu.be/${clip.youtube_video_id}`
    : (clip.upload_tip ? `Upload tip: ${clip.upload_tip}` : '');
  document.getElementById('m-feedback-note').value = '';
  document.getElementById('modal').classList.add('open');
}

function vField(label, key, multiline = false) {
  const val = esc(packData[key] || '');
  const ctrl = multiline
    ? `<textarea id="vp-${key}" class="viral-input" rows="3" oninput="syncPackData()">${val}</textarea>`
    : `<input id="vp-${key}" class="viral-input" value="${val}" oninput="syncPackData()" />`;
  return `<div class="viral-field">
    <div class="vlabel"><span>${esc(label)}</span><button class="copy-btn" type="button" onclick="copyPack('${key}')">Copy</button></div>
    ${ctrl}
  </div>`;
}

function syncPackData() {
  const getVal = id => {
    const el = document.getElementById(id);
    return el ? el.value : '';
  };
  packData.title = getVal('vp-title');
  packData.description = getVal('vp-description');
  packData.hashtags = getVal('vp-hashtags');
  packData.tags = getVal('vp-tags');
  packData.best_upload_time = getVal('vp-best_upload_time');
  packData.upload_tip = getVal('vp-upload_tip');
  packData.all = `TITLE:\n${packData.title}\n\nDESCRIPTION:\n${packData.description}\n\nHASHTAGS:\n${packData.hashtags}\n\nTAGS:\n${packData.tags}\n\nBEST TIME TO POST:\n${packData.best_upload_time}\n\nUPLOAD TIP:\n${packData.upload_tip}\n\nWHY VIRAL:\n${packData.why_viral || ''}`;
  const mTitle = document.getElementById('m-title');
  if (mTitle) mTitle.value = `${packData.title} ${packData.hashtags}`.trim();
  const pill = document.getElementById('m-best-time-pill');
  if (pill && packData.best_upload_time) pill.textContent = 'Best time: ' + packData.best_upload_time;
}

async function saveViralPack() {
  if (!currentClip) return;
  syncPackData();
  const st = document.getElementById('vp-save-status');
  if (st) st.textContent = 'Saving...';
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/update-pack`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        title: packData.title,
        description: packData.description,
        hashtags: packData.hashtags,
        tags: packData.tags,
        best_upload_time: packData.best_upload_time,
        upload_tip: packData.upload_tip
      })
    });
    const d = await r.json();
    if (d.ok) {
      currentClip = d;
      if (st) st.textContent = 'Saved!';
      await fetchClips();
    } else {
      if (st) st.textContent = d.error || 'Save failed';
    }
  } catch (e) {
    if (st) st.textContent = 'Save failed: ' + e;
  }
}

async function forceViral() {
  if (!currentClip) return;
  const btn = document.getElementById('m-force-viral-btn');
  const st = document.getElementById('m-upload-status');
  const label = 'Go Viral - Generate SEO + Captions + Hashtags';
  if (btn) { btn.disabled = true; btn.textContent = 'Generating viral pack...'; }
  if (st) st.textContent = 'Writing SEO title, description, hashtags and tags...';
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/force-viral`, {method: 'POST'});
    const d = await r.json();
    if (d.ok) {
      currentClip = d;
      renderViral(currentClip);
      setModalTab('viral');
      const tEl = document.getElementById('m-title');
      if (tEl) tEl.value = `${d.title || ''} ${(d.hashtags || []).join(' ')}`.trim();
      if (st) st.textContent = 'Viral pack ready: title, description, hashtags and SEO tags are set.';
      await fetchClips();
    } else {
      if (st) st.textContent = '';
      alert(d.error || 'Could not generate the viral pack.');
    }
  } catch (e) {
    alert('Go Viral failed: ' + e);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = label; }
  }
}

function renderViral(clip) {
  const el = document.getElementById('m-viral');
  const min = (clip.viral_pack && clip.viral_pack.min_score) || 8;
  const pack = clip.viral_pack;
  if (pack) {
    const hashtags = (pack.hashtags || []).join(' ');
    const tags = (pack.tags || []).join(', ');
    const bestTime = pack.best_upload_time || bestTimeText(clip);
    packData = {
      title: pack.title || clip.title || '',
      description: pack.description || '',
      hashtags: hashtags,
      tags: tags,
      best_upload_time: bestTime,
      upload_tip: pack.upload_tip || '',
      trend: (pack.trend_hashtags || []).join(' '),
      why_viral: pack.why_viral || clip.reason || '',
      all: ''
    };
    el.className = 'viral-panel';
    el.innerHTML = `<h4>Viral Pack Unlocked - ${clip.score}/10 (Editable)</h4>
      ${vField('Title', 'title', false)}
      ${vField('Description (includes viral hashtags)', 'description', true)}
      ${vField('Viral Hashtags', 'hashtags', false)}
      ${vField('SEO Tags', 'tags', true)}
      ${vField('Best Time to Post (IST)', 'best_upload_time', false)}
      ${vField('Upload Tip', 'upload_tip', true)}
      <div class="viral-field"><div class="vlabel"><span>Trending Right Now</span><button class="copy-btn" type="button" onclick="copyPack('trend')">Copy</button></div><div class="vvalue">${esc(packData.trend || '-')}</div></div>
      <div class="viral-field"><div class="vlabel"><span>Why This Can Go Viral</span></div><div class="vvalue">${esc(packData.why_viral || '-')}</div></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
        <button type="button" class="green" onclick="saveViralPack()">Save Viral Pack</button>
        <button type="button" class="primary" onclick="copyPack('all')">Copy Full Upload Pack</button>
        <span id="vp-save-status" style="font-size:12px;color:var(--accent);"></span>
      </div>`;
    syncPackData();
  } else {
    packData = {};
    el.className = 'viral-panel locked';
    el.innerHTML = `<h4>Viral Pack Locked - ${clip.score}/10</h4>
      <div class="vvalue">Needs ${min}/10 or higher to unlock automatically. You can still force a full pack for this clip now with the button below.</div>
      ${clip.reason ? `<div style="font-size:12px;color:var(--muted);margin-top:8px">AI reason: ${esc(clip.reason)}</div>` : ''}
      <div style="margin-top:10px;"><button type="button" class="primary" onclick="forceViral()">Go Viral - Generate SEO, Captions &amp; Hashtags</button></div>`;
  }
}

function renderCovers(clip) {
  const grid = document.getElementById('m-covers-grid');
  const dl = document.getElementById('m-cover-download');
  const covers = (clip && clip.covers) || [];
  const selected = Number((clip && clip.selected_cover) || 1);
  if (!covers.length) {
    grid.innerHTML = '<div style="grid-column:1/-1;font-size:12px;color:var(--muted);">No cover images yet. Click <b>Generate 3 Covers</b> to create 3 viral thumbnail options.</div>';
    if (dl) dl.style.display = 'none';
    return;
  }
  const active = covers.find(c => Number(c.index) === selected) || covers[0];
  if (dl && active) {
    dl.href = active.url;
    dl.style.display = 'inline-block';
  }
  const applyBtn = document.getElementById('m-apply-thumb');
  if (applyBtn) {
    const canApply = !!(clip && clip.youtube_video_id);
    applyBtn.style.display = canApply ? 'inline-block' : 'none';
    applyBtn.textContent = (clip && clip.thumbnail_status === 'ok') ? 'Cover synced' : 'Set as Shorts cover';
  }
  grid.innerHTML = covers.map(c => {
    const isSel = Number(c.index) === Number(active.index);
    return `<div class="cover-card ${isSel ? 'selected' : ''}" onclick="selectCover(${Number(c.index)})">
      <img src="${esc(c.url)}?t=${Date.now()}" alt="${esc(c.style)}" />
      <div class="cover-foot"><span>${esc(c.style)}</span><span>${isSel ? 'Selected' : 'Pick'}</span></div>
    </div>`;
  }).join('');
}

async function generateCovers() {
  if (!currentClip) return;
  const btn = document.getElementById('m-gen-covers-btn');
  btn.disabled = true;
  btn.textContent = 'Generating...';
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/generate-covers`, {method: 'POST'});
    const d = await r.json();
    if (d.ok) {
      currentClip.covers = d.covers;
      currentClip.selected_cover = d.selected_cover;
      renderCovers(currentClip);
      await fetchClips();
    } else {
      alert(d.error || 'Could not generate covers.');
    }
  } catch (e) {
    alert('Cover generation failed: ' + e);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Generate 3 Covers';
  }
}

async function selectCover(idx) {
  if (!currentClip) return;
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/select-cover`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({index: idx})
    });
    const d = await r.json();
    if (d.ok) {
      currentClip.selected_cover = d.selected_cover;
      renderCovers(currentClip);
      await fetchClips();
    }
  } catch (e) {}
}

function updateTeaserUI() {
  const on = !!(document.getElementById('m-teaser') && document.getElementById('m-teaser').checked);
  const srcSel = document.getElementById('m-teaser-source');
  const manual = !!srcSel && srcSel.value === 'manual';
  const manualRow = document.getElementById('m-teaser-manual');
  if (manualRow) manualRow.style.display = (on && manual) ? 'grid' : 'none';
  const badge = document.getElementById('m-teaser-badge');
  if (badge) {
    badge.textContent = on ? (manual ? 'MANUAL' : 'AUTO') : 'OFF';
    badge.className = 'teaser-badge' + (on ? (manual ? ' warn' : ' on') : '');
  }
  const s = document.getElementById('m-teaser-start');
  const e = document.getElementById('m-teaser-end');
  if (on && manual && s && e && (!s.value || !e.value) && currentClip) {
    s.value = Number(currentClip.teaser_start || 0).toFixed(1);
    e.value = Number(currentClip.teaser_end || 0).toFixed(1);
  }
}

function teaserEligible(clip) {
  const dur = (clip.trim_end || 0) - (clip.trim_start || 0);
  return dur >= 20 && !!clip.output_path && !(clip.youtube_status === 'uploaded' || !!clip.youtube_video_id);
}

async function applyTeaserBatch(btn) {
  const eligible = allClips.filter(teaserEligible);
  if (!eligible.length) {
    alert('No eligible clips: each needs a rendered MP4 of 20s or longer that is not uploaded yet.');
    return;
  }
  if (!confirm(`Re-render ${eligible.length} clip(s) with a cold-open teaser?\nThis rebuilds each MP4 and can take a while.`)) return;
  if (btn) btn.disabled = true;
  let done = 0;
  let failed = 0;
  for (const c of eligible) {
    if (btn) btn.textContent = `Applying teaser ${done + 1}/${eligible.length}...`;
    try {
      const r = await fetch(`/api/clips/${c.id}/rerender`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({teaser_enabled: true, teaser_mode: 'move'})
      });
      const d = await r.json();
      if (d && d.status === 'failed') failed++;
    } catch (e) {
      failed++;
    }
    done++;
    await fetchClips();
  }
  if (btn) {
    btn.disabled = false;
    btn.textContent = `Apply teaser to eligible clips (${eligible.length}/${allClips.length})`;
  }
  alert(`Teaser batch complete: ${done - failed} re-rendered, ${failed} failed.`);
}

async function applyThumbnailFor(clipId, btn) {
  if (btn) { btn.disabled = true; btn.textContent = 'Setting cover...'; }
  try {
    const r = await fetch(`/api/clips/${clipId}/apply-thumbnail`, {method: 'POST'});
    const d = await r.json();
    if (d.ok) {
      if (btn) btn.textContent = 'Cover synced';
      alert('Cover applied as the Short thumbnail.');
    } else {
      if (btn) btn.textContent = 'Set as Shorts cover';
      alert(d.error || 'Could not set the cover.');
    }
    await fetchClips();
  } catch (e) {
    if (btn) btn.textContent = 'Set as Shorts cover';
    alert('Thumbnail update failed: ' + e);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function applyThumbnailNow() {
  if (!currentClip) return;
  await applyThumbnailFor(currentClip.id, document.getElementById('m-apply-thumb'));
}

function getFc() {
  return {
    x: parseFloat(document.getElementById('fc-x').value) || 0,
    y: parseFloat(document.getElementById('fc-y').value) || 0,
    w: parseFloat(document.getElementById('fc-w').value) || 19,
    h: parseFloat(document.getElementById('fc-h').value) || 22
  };
}

function setFc(box) {
  let w = Math.max(5, Math.min(95, box.w));
  let h = Math.max(5, Math.min(95, box.h));
  let x = Math.max(0, Math.min(100 - w, box.x));
  let y = Math.max(0, Math.min(100 - h, box.y));
  document.getElementById('fc-x').value = Math.round(x);
  document.getElementById('fc-y').value = Math.round(y);
  document.getElementById('fc-w').value = Math.round(w);
  document.getElementById('fc-h').value = Math.round(h);
  drawFcBox();
}

function drawFcBox() {
  const box = getFc();
  const nw = Math.max(5, Math.min(95, box.w));
  const nh = Math.max(5, Math.min(95, box.h));
  const nx = Math.max(0, Math.min(100 - nw, box.x));
  const ny = Math.max(0, Math.min(100 - nh, box.y));
  const el = document.getElementById('fc-box');
  el.style.left = nx + '%';
  el.style.top = ny + '%';
  el.style.width = nw + '%';
  el.style.height = nh + '%';
  drawPreview();
}

function fcPreset(x, y, w, h) {
  setFc({x: x * 100, y: y * 100, w: w * 100, h: h * 100});
}

function getGp() {
  return {
    x: parseFloat(document.getElementById('gp-x').value) || 0,
    y: parseFloat(document.getElementById('gp-y').value) || 0,
    w: parseFloat(document.getElementById('gp-w').value) || 56,
    h: parseFloat(document.getElementById('gp-h').value) || 100
  };
}

function setGp(box) {
  let w = Math.max(5, Math.min(100, box.w));
  let h = Math.max(5, Math.min(100, box.h));
  let x = Math.max(0, Math.min(100 - w, box.x));
  let y = Math.max(0, Math.min(100 - h, box.y));
  document.getElementById('gp-x').value = Math.round(x);
  document.getElementById('gp-y').value = Math.round(y);
  document.getElementById('gp-w').value = Math.round(w);
  document.getElementById('gp-h').value = Math.round(h);
  drawGpBox();
}

function drawGpBox() {
  const box = getGp();
  const nw = Math.max(5, Math.min(100, box.w));
  const nh = Math.max(5, Math.min(100, box.h));
  const nx = Math.max(0, Math.min(100 - nw, box.x));
  const ny = Math.max(0, Math.min(100 - nh, box.y));
  const el = document.getElementById('gp-box');
  el.style.left = nx + '%';
  el.style.top = ny + '%';
  el.style.width = nw + '%';
  el.style.height = nh + '%';
  drawPreview();
}

function gpPreset(x, y, w, h) {
  setGp({x: x * 100, y: y * 100, w: w * 100, h: h * 100});
}

let fcDrag = null;

function boxStartDrag(ev, target, mode) {
  ev.preventDefault();
  ev.stopPropagation();
  const rect = document.getElementById('fc-wrap').getBoundingClientRect();
  fcDrag = {
    target: target,
    mode: mode,
    startX: ev.clientX,
    startY: ev.clientY,
    width: rect.width || 1,
    height: rect.height || 1,
    orig: target === 'gp' ? getGp() : getFc()
  };
  window.addEventListener('pointermove', fcMove);
  window.addEventListener('pointerup', fcEnd, {once: true});
}

function fcMove(ev) {
  if (!fcDrag) return;
  const dx = (ev.clientX - fcDrag.startX) / fcDrag.width * 100;
  const dy = (ev.clientY - fcDrag.startY) / fcDrag.height * 100;
  let {x, y, w, h} = fcDrag.orig;
  const mode = fcDrag.mode;
  if (mode === 'move') {
    x += dx;
    y += dy;
  } else {
    if (mode.includes('w')) { x += dx; w -= dx; }
    if (mode.includes('e')) { w += dx; }
    if (mode.includes('n')) { y += dy; h -= dy; }
    if (mode.includes('s')) { h += dy; }
  }
  if (fcDrag.target === 'gp') setGp({x, y, w, h});
  else setFc({x, y, w, h});
}

function fcEnd() {
  fcDrag = null;
  window.removeEventListener('pointermove', fcMove);
}

async function autoFace() {
  if (!currentClip) return;
  const st = document.getElementById('m-upload-status');
  st.textContent = 'Detecting face on the raw frame...';
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/detect-face`, {method: 'POST'});
    const d = await r.json();
    if (d.ok && d.box) {
      setFc({
        x: d.box.x_pct * 100,
        y: d.box.y_pct * 100,
        w: d.box.w_pct * 100,
        h: d.box.h_pct * 100
      });
      st.textContent = `Face detected (${d.box.faces || 1} face). Drag to fine-tune.`;
    } else {
      st.textContent = d.error || 'No face found. Use a preset or drag manually.';
    }
  } catch (e) {
    st.textContent = 'Face detect failed: ' + e;
  }
}

function closeModal() {
  document.getElementById('modal').classList.remove('open');
  document.getElementById('m-video').pause();
}
function closeMemory() { document.getElementById('memory-modal').classList.remove('open'); }
function setTrimStart() { document.getElementById('m-tstart').value = document.getElementById('m-video').currentTime.toFixed(2); }
function setTrimEnd() { document.getElementById('m-tend').value = document.getElementById('m-video').currentTime.toFixed(2); }
function copyMeta() { navigator.clipboard.writeText(document.getElementById('m-title').value); }
function copyPack(key) {
  const value = packData[key] || '';
  if (!value) return;
  navigator.clipboard.writeText(value);
}

async function rerender() {
  if (!currentClip) return;
  let caps = [];
  try {
    caps = JSON.parse(document.getElementById('m-caps').value || '[]');
  } catch (e) {
    alert('Captions JSON is invalid: ' + e);
    return;
  }
  const body = {
    trim_start: parseFloat(document.getElementById('m-tstart').value) || 0,
    trim_end: parseFloat(document.getElementById('m-tend').value) || 0,
    look: document.getElementById('m-look').value,
    category: document.getElementById('m-category').value,
    captions: caps,
    facecam_zoom: parseFloat(document.getElementById('fc-zoom').value) || 1,
    facecam: {
      x_pct: (parseFloat(document.getElementById('fc-x').value) || 0) / 100,
      y_pct: (parseFloat(document.getElementById('fc-y').value) || 0) / 100,
      w_pct: (parseFloat(document.getElementById('fc-w').value) || 19) / 100,
      h_pct: (parseFloat(document.getElementById('fc-h').value) || 22) / 100
    },
    save_facecam_default: document.getElementById('fc-save-def').checked,
    gameplay: {
      x_pct: (parseFloat(document.getElementById('gp-x').value) || 0) / 100,
      y_pct: (parseFloat(document.getElementById('gp-y').value) || 0) / 100,
      w_pct: (parseFloat(document.getElementById('gp-w').value) || 56) / 100,
      h_pct: (parseFloat(document.getElementById('gp-h').value) || 100) / 100
    },
    save_gameplay_default: document.getElementById('gp-save-def').checked,
    teaser_enabled: !!(document.getElementById('m-teaser') && document.getElementById('m-teaser').checked),
    teaser_mode: (document.getElementById('m-teaser-mode') ? document.getElementById('m-teaser-mode').value : 'move'),
    teaser_start: (document.getElementById('m-teaser-source') && document.getElementById('m-teaser-source').value === 'manual')
      ? (parseFloat(document.getElementById('m-teaser-start').value) || 0) : null,
    teaser_end: (document.getElementById('m-teaser-source') && document.getElementById('m-teaser-source').value === 'manual')
      ? (parseFloat(document.getElementById('m-teaser-end').value) || 0) : null,
    seamless_loop: !!(document.getElementById('m-loop') && document.getElementById('m-loop').checked),
    hook_text: (document.getElementById('m-hook') ? document.getElementById('m-hook').value.trim() : '')
  };
  document.getElementById('m-upload-status').textContent = 'Re-rendering...';
  await fetch(`/api/clips/${currentClip.id}/rerender`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  await fetchClips();
  openClip(currentClip.id);
}

async function classifyNow() {
  if (!currentClip) return;
  const st = document.getElementById('m-upload-status');
  st.textContent = 'Classifying captions...';
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/classify`, {method: 'POST'});
    const d = await r.json();
    if (d.ok) {
      st.textContent = `Clip type: ${d.category_label || d.category}`;
      await fetchClips();
      openClip(currentClip.id);
    } else {
      st.textContent = d.error || 'Classification failed.';
    }
  } catch (e) {
    st.textContent = 'Classification failed: ' + e;
  }
}

function renderRank(clip) {
  const el = document.getElementById('m-rank');
  const a = clip.analysis || {};
  const dims = [['Hook', a.hook], ['Payoff', a.payoff], ['Energy', a.energy], ['Unique', a.uniqueness], ['Retention', a.retention]];
  const chips = dims.map(([name, value]) => {
    const num = Number(value || 0);
    const cls = num >= 7 ? 'good' : (num <= 4 ? 'bad' : '');
    return `<span class="rank-chip ${cls}">${name} ${num.toFixed(1)}</span>`;
  }).join('');
  const idx = Number(clip.viral_index || 0).toFixed(1);
  const rub = Number(clip.rubric_score || 0).toFixed(1);
  const sig = Number(clip.signal_score || 0).toFixed(1);
  const ai = clip.model_score ? ` &middot; AI said ${clip.model_score}/10` : '';
  el.innerHTML = `<div class="rank-head">
      <strong>Rank ${clip.score || 0}/10</strong>
      <span>blended ${idx} &middot; rubric ${rub} &middot; signals ${sig}${ai}</span>
    </div>
    <div class="rank-chips">${chips || '<span class="rank-chip">not analysed yet</span>'}</div>
    ${a.what_happens ? `<div class="rank-line"><b>What happens:</b> ${esc(a.what_happens)}</div>` : ''}
    ${a.weakness ? `<div class="rank-line"><b>Weakness:</b> ${esc(a.weakness)}</div>` : ''}
    ${clip.rank_note ? `<div class="rank-line">${esc(clip.rank_note)}</div>` : ''}
    ${clip.rank_legacy ? '<div class="rank-line" style="color:var(--warn)">Legacy clip: scored before the rubric existed. Press Re-analyze Rank for an honest verdict.</div>' : ''}
    ${clip.rank_demoted ? '<div class="rank-line" style="color:var(--warn)">Demoted: outside the best 20% of its batch, so the viral pack stays locked.</div>' : ''}`;
}

async function reanalyze() {
  if (!currentClip) return;
  const st = document.getElementById('m-upload-status');
  const btn = event && event.target ? event.target : null;
  if (btn) btn.disabled = true;
  st.textContent = 'Re-analysing audio and rebuilding the rank...';
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/reanalyze`, {method: 'POST'});
    const d = await r.json();
    if (!r.ok || d.ok === false || d.error) {
      st.textContent = 'Re-analysis failed: ' + (d.error || 'unknown error');
      return;
    }
    currentClip = d;
    fillModal(d);
    st.textContent = `Rank updated: ${d.score}/10 (${d.rank_note || 'no details'})`;
    await fetchClips();
  } catch (e) {
    st.textContent = 'Re-analysis failed: ' + e;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function loadStorage() {
  const el = document.getElementById('storage-line');
  if (!el) return;
  try {
    const r = await fetch('/api/storage');
    const d = await r.json();
    el.innerHTML = `<b>Storage:</b> ${d.total_clips} clip(s) on disk &middot; auto-delete after
      <b>${d.retention_days} days</b> (checked every ${d.cleanup_interval_hours}h).
      ${d.keep_uploaded_clips ? 'Uploaded clips keep their YouTube link after local files are purged.' : ''}`;
  } catch (e) {
    el.textContent = 'Storage info unavailable.';
  }
}

async function deleteClip() {
  if (!currentClip) return;
  const uploaded = currentClip.youtube_status === 'uploaded' || !!currentClip.youtube_video_id;
  const msg = uploaded
    ? `Delete "${currentClip.title}"?\n\nThe YouTube upload stays online (https://youtu.be/${currentClip.youtube_video_id}); only the local clip record and files are removed.`
    : `Delete "${currentClip.title}" permanently?\n\nThis removes the clip record, the rendered MP4, its subtitles and the raw segment for this clip. This cannot be undone.`;
  if (!confirm(msg)) return;
  const st = document.getElementById('m-upload-status');
  st.textContent = 'Deleting clip...';
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/delete`, {method: 'POST'});
    const d = await r.json();
    if (!d.ok) {
      st.textContent = 'Delete failed: ' + (d.error || 'unknown error');
      return;
    }
    closeModal();
    currentClip = null;
    await fetchClips();
  } catch (e) {
    st.textContent = 'Delete failed: ' + e;
  }
}

async function setApprove(val) {
  if (!currentClip) return;
  await fetch(`/api/clips/${currentClip.id}/approve`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({approved: val})
  });
  closeModal();
  fetchClips();
}

async function sendFeedback(outcome) {
  if (!currentClip) return;
  const note = document.getElementById('m-feedback-note').value.trim();
  const st = document.getElementById('m-upload-status');
  st.textContent = 'Saving lesson into viral memory...';
  try {
    await fetch(`/api/clips/${currentClip.id}/feedback`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({outcome: outcome, note: note})
    });
    st.textContent = 'Saved. The AI will read this before the next clip.';
    await loadMemory();
  } catch (e) {
    st.textContent = 'Feedback failed: ' + e;
  }
}

let wasUploadActive = false;

function fmtMB(bytes) {
  return (Number(bytes || 0) / (1024 * 1024)).toFixed(1) + ' MB';
}

function fmtDuration(sec) {
  if (sec === null || sec === undefined || !isFinite(sec)) return 'estimating...';
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return s + 's';
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return `${m}m ${rem}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

function renderUploadProgress(u) {
  const panel = document.getElementById('upload-progress-panel');
  const mProg = document.getElementById('m-upload-progress');
  const hasItems = u && Array.isArray(u.items) && u.items.length > 0;
  if (!u || (!u.active && !hasItems)) {
    if (panel) panel.className = 'upload-panel';
    if (mProg) mProg.className = 'm-upload-progress';
    return;
  }

  const pct = Number(u.percent || 0).toFixed(1);
  const doneBytes = fmtMB(u.bytes_done);
  const totalBytes = fmtMB(u.bytes_total);
  const speedTxt = u.speed_mbps > 0 ? ` · ${u.speed_mbps.toFixed(1)} Mbps` : '';
  const etaTxt = u.active
    ? `ETA: ${fmtDuration(u.eta_seconds)}${speedTxt}`
    : `Finished in ${fmtDuration(u.elapsed_seconds)}`;

  if (panel) {
    const stateCls = u.active ? 'active' : (u.failed > 0 && u.uploaded === 0 ? 'error' : 'done');
    panel.className = `upload-panel show ${stateCls}`;

    const badge = document.getElementById('up-badge');
    badge.className = `upload-badge ${u.active ? '' : stateCls}`;
    badge.textContent = u.active ? 'Uploading' : (u.failed > 0 && u.uploaded === 0 ? 'Failed' : 'Completed');

    const titleEl = document.getElementById('up-title');
    if (u.active && u.current) {
      titleEl.textContent = `${u.current.title || 'Uploading clip'} (${u.current.percent}%)`;
    } else {
      titleEl.textContent = u.message || (u.active ? 'Uploading...' : 'Upload complete');
    }

    document.getElementById('up-dismiss').style.display = u.active ? 'none' : 'inline-block';

    const bar = document.getElementById('up-bar');
    bar.className = `upload-bar-fill ${u.active ? '' : stateCls}`;
    bar.style.width = `${pct}%`;

    const doneCount = u.uploaded + (u.active && u.current ? 0 : 0);
    const failNote = u.failed ? ` (${u.failed} failed)` : '';
    document.getElementById('up-clips').innerHTML = `<strong>${doneCount} / ${u.total}</strong> clip(s) uploaded${failNote}`;
    document.getElementById('up-bytes').innerHTML = `<strong>${pct}%</strong> (${doneBytes} / ${totalBytes})`;
    document.getElementById('up-eta').textContent = etaTxt;

    const qEl = document.getElementById('up-queue');
    if (u.items.length > 1) {
      qEl.style.display = 'flex';
      qEl.innerHTML = u.items.map((it, idx) => {
        const label = it.status === 'uploading'
          ? `${idx + 1}. ${it.title || it.id} (${it.percent}%)`
          : `${idx + 1}. ${it.title || it.id}`;
        return `<span class="upload-q-item ${esc(it.status)}" title="${esc(it.error || it.status)}">${esc(label)}</span>`;
      }).join('');
    } else {
      qEl.style.display = 'none';
      qEl.innerHTML = '';
    }
  }

  // Update modal progress if the modal is open for the currently uploading clip
  if (mProg && currentClip && document.getElementById('modal').classList.contains('open')) {
    const match = u.items.find(it => it.id === currentClip.id);
    if (match && (u.active || match.status === 'uploading')) {
      mProg.className = 'm-upload-progress show';
      const curPct = (u.current && u.current.id === currentClip.id) ? u.current.percent : match.percent;
      document.getElementById('m-up-bar').className = 'upload-bar-fill';
      document.getElementById('m-up-bar').style.width = `${Number(curPct || 0).toFixed(1)}%`;
      document.getElementById('m-up-bytes').textContent = `${Number(curPct || 0).toFixed(1)}% (${doneBytes} / ${totalBytes})`;
      document.getElementById('m-up-eta').textContent = etaTxt;
      if (match.status === 'uploading') {
        document.getElementById('m-upload-status').textContent =
          `Uploading to YouTube: ${Number(curPct || 0).toFixed(1)}% (${doneBytes} / ${totalBytes}) · ETA ${fmtDuration(u.eta_seconds)}`;
      }
    } else if (!u.active) {
      mProg.className = 'm-upload-progress';
    }
  }
}

async function pollUploadStatus() {
  try {
    const r = await fetch('/api/upload-status');
    const u = await r.json();
    renderUploadProgress(u);
    if (wasUploadActive && !u.active) {
      fetchClips();
      loadMemory();
    }
    wasUploadActive = !!u.active;
  } catch (e) {}
}

async function dismissUploadProgress() {
  try {
    await fetch('/api/upload-status/reset', {method: 'POST'});
    renderUploadProgress(null);
  } catch (e) {}
}

async function uploadNow() {
  if (!currentClip) return;
  // Task 5: below-threshold clips have no viral pack, so this is a manual override only.
  if (!currentClip.viral_pack) {
    const ok = confirm(`This clip scored ${currentClip.score || 0}/10, below the ${8}/10 viral gate.\n` +
      'It has no description, viral tags or hashtags yet. Upload it anyway?');
    if (!ok) return;
  }
  const btn = document.getElementById('m-upload-btn');
  const st = document.getElementById('m-upload-status');
  btn.disabled = true;
  btn.textContent = 'Uploading...';
  st.textContent = 'Starting upload to YouTube (private)...';
  let queued = false;
  const fastPoll = setInterval(pollUploadStatus, 450);
  setTimeout(pollUploadStatus, 150);
  try {
    const r = await fetch(`/api/clips/${currentClip.id}/upload`, {method: 'POST'});
    const data = await r.json();
    await pollUploadStatus();
    if (data.ok && data.queued) {
      queued = true;
      const pos = data.position || 1;
      st.textContent = 'Queued for upload (position ' + pos + '). It starts automatically when the current upload finishes.';
      btn.textContent = 'Queued #' + pos;
      btn.disabled = true;
      await pollUploadStatus();
      await fetchClips();
      return;
    }
    if (data.ok && data.youtube_video_id) {
      const thumbNote = data.thumbnail_status && String(data.thumbnail_status).startsWith('error:')
        ? ' - cover NOT applied: ' + String(data.thumbnail_status).slice(7)
        : (data.thumbnail_status === 'ok' ? ' - cover applied.' : '');
      st.textContent = `Uploaded: https://youtu.be/${data.youtube_video_id}${thumbNote}`;
      await fetchClips();
      openClip(currentClip.id);
      await loadMemory();
    } else {
      st.textContent = `Upload failed: ${data.error || 'Unknown error'}`;
      alert('Upload failed: ' + (data.error || 'Unknown error'));
    }
  } catch (e) {
    st.textContent = 'Upload failed: ' + e;
    alert('Upload failed: ' + e);
  } finally {
    clearInterval(fastPoll);
    if (!queued) {
      btn.disabled = false;
      if (!currentClip || (!currentClip.youtube_video_id && currentClip.youtube_status !== 'uploaded')) {
        btn.textContent = 'Upload to YouTube (Private)';
      }
    }
  }
}

async function clipNow() {
  await fetch('/api/clip-now', {method: 'POST'});
  setTimeout(fetchClips, 1500);
}

async function processVod() {
  const src = document.getElementById('vod-input').value.trim();
  if (!src) return;
  await fetch('/api/process-vod', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({source: src})
  });
  alert('Started processing in the background. Clip count is automatic based on video length.');
}

async function loadTrends() {
  try {
    const r = await fetch('/api/trends');
    const t = await r.json();
    const age = t.cache_age_minutes ? `${t.cache_age_minutes} min old` : 'fresh';
    document.getElementById('trend-age').textContent = t.offline ? 'OFFLINE FALLBACK' : (t.stale ? 'STALE CACHE' : `checked ${age}`);
    const tags = (t.hashtags || []).map(tag => `<span>${esc(tag)}</span>`).join('');
    const google = (t.google_trends || []).length ? esc((t.google_trends || []).join(', ')) : 'none right now';
    const videos = (t.top_videos || []).map(v =>
      `<div>&bull; <a href="${esc(v.url)}" target="_blank" rel="noopener">${esc(v.title)}</a> <span style="color:var(--muted)">(${Number(v.views || 0).toLocaleString()} views)</span></div>`
    ).join('');
    const stats = t.title_stats || {};
    document.getElementById('trend-body').innerHTML = `
      <div class="trend-tags">${tags || '<span>no tags</span>'}</div>
      <div>Google Trends: ${google}</div>
      <div>Keywords: ${esc((t.keywords || []).join(', '))}</div>
      <div style="margin-top:6px;color:var(--muted)">Winning title shape: ~${esc(stats.avg_title_words || 0)} words, ${esc(stats.emoji_title_pct || 0)}% emoji, ${esc(stats.question_title_pct || 0)}% question hooks.</div>
      <div style="margin-top:8px">${videos || 'No Shorts data (offline fallback).'}</div>`;
  } catch (e) {
    document.getElementById('trend-body').textContent = 'Trend research unavailable: ' + e;
  }
}

async function refreshTrends() {
  document.getElementById('trend-body').textContent = 'Researching Google Trends + top GTA 6 Shorts (may take ~30 seconds)...';
  try {
    await fetch('/api/trends/refresh', {method: 'POST'});
  } catch (e) {}
  await loadTrends();
}

let frameImg = null;

function loadPreviewFrame(clipId) {
  const url = `/api/clips/${clipId}/raw-frame?t=${Date.now()}`;
  document.getElementById('fc-img').src = url;
  frameImg = new Image();
  frameImg.onload = drawPreview;
  frameImg.onerror = drawPreview;
  frameImg.src = url;
  drawPreview();
}

function pvCover(sx, sy, sw, sh, dx, dy, dw, dh) {
  const scale = Math.max(dw / Math.max(1, sw), dh / Math.max(1, sh));
  const w = sw * scale;
  const h = sh * scale;
  return {x: dx + (dw - w) / 2, y: dy + (dh - h) / 2, w: w, h: h};
}

function pvChip(ctx, text, x, y, color) {
  ctx.font = '600 9px ui-sans-serif, system-ui, sans-serif';
  const w = Math.ceil(ctx.measureText(text).width) + 12;
  ctx.fillStyle = 'rgba(0,0,0,0.66)';
  ctx.fillRect(x, y, w, 15);
  ctx.fillStyle = color;
  ctx.fillRect(x, y, 2, 15);
  ctx.fillStyle = '#e5e7eb';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + 6, y + 8);
}

function drawPreview() {
  const cv = document.getElementById('layout-preview');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  if (!ctx) return;
  const W = cv.width;
  const H = cv.height;
  const half = Math.floor(H / 2);
  const topH = half;
  const botH = H - half;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#05070c';
  ctx.fillRect(0, 0, W, H);

  const ready = frameImg && frameImg.complete && frameImg.naturalWidth > 0;
  const sw = ready ? frameImg.naturalWidth : 1920;
  const sh = ready ? frameImg.naturalHeight : 1080;
  const zoom = parseFloat((document.getElementById('fc-zoom') || {}).value) || 1;

  function drawHalf(box, dy, dh, zoomInner, label, tone) {
    let bw = Math.max(1, (box.w / 100) * sw);
    let bh = Math.max(1, (box.h / 100) * sh);
    let bx = Math.max(0, Math.min(sw - bw, (box.x / 100) * sw));
    let by = Math.max(0, Math.min(sh - bh, (box.y / 100) * sh));
    if (zoomInner > 1) {
      const fw = Math.max(1, bw / zoomInner);
      const fh = Math.max(1, bh / zoomInner);
      bx = Math.max(0, Math.min(sw - fw, bx + (bw - fw) / 2));
      by = Math.max(0, Math.min(sh - fh, by + (bh - fh) / 2));
      bw = fw;
      bh = fh;
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, dy, W, dh);
    ctx.clip();
    if (ready) {
      const r = pvCover(bx, by, bw, bh, 0, dy, W, dh);
      ctx.drawImage(frameImg, bx, by, bw, bh, r.x, r.y, r.w, r.h);
    } else {
      ctx.fillStyle = '#0b101a';
      ctx.fillRect(0, dy, W, dh);
      ctx.fillStyle = '#1f2a3a';
      ctx.font = '11px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('loading frame...', W / 2, dy + dh / 2);
      ctx.textAlign = 'left';
    }
    ctx.restore();
    pvChip(ctx, label, 6, dy + 6, tone);
  }

  drawHalf(getGp(), 0, topH, 1, 'GAMEPLAY', '#38bdf8');
  drawHalf(getFc(), topH, botH, zoom, zoom > 1 ? `FACECAM ${zoom.toFixed(2)}x` : 'FACECAM', '#b8ff3c');

  ctx.strokeStyle = 'rgba(255,255,255,0.22)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, topH + 0.5);
  ctx.lineTo(W, topH + 0.5);
  ctx.stroke();

  const note = document.getElementById('preview-note');
  if (note) note.textContent = `${sw}x${sh} source - 1080x1920 out`;
}

async function loadSeo() {
  const body = document.getElementById('seo-body');
  if (!body) return;
  const ageEl = document.getElementById('seo-age');
  try {
    const r = await fetch('/api/seo-tags');
    const d = await r.json();
    if (ageEl) {
      ageEl.textContent = d.stale ? '(stale cache)' : (d.offline ? '(offline fallback)' : '(fresh)');
    }
    const tags = (d.top_tags || []).slice(0, 12).map(t => `<span>${esc(t)}</span>`).join('');
    const hash = (d.top_hashtags || []).map(t => `<span>${esc(t)}</span>`).join('');
    const src = (d.sources || []).map(s =>
      `<div>&bull; <a href="${esc(s.url)}" target="_blank" rel="noopener">${esc(s.title)}</a> <span style="color:var(--muted)">(${Number(s.views || 0).toLocaleString()} views)</span></div>`
    ).join('');
    body.innerHTML = `
      <div style="color:var(--muted)">${esc(d.videos_analyzed || 0)} high-view videos scanned, ${esc(d.tags_found || 0)} proven tags learned.</div>
      <div class="trend-tags">${tags || '<span>no tags learned yet</span>'}</div>
      <div class="trend-tags">${hash}</div>
      ${src || '<div style="color:var(--muted)">No live sources yet - using evergreen fallback tags.</div>'}`;
  } catch (e) {
    body.textContent = 'SEO tags unavailable: ' + e;
  }
}

async function refreshSeo() {
  const body = document.getElementById('seo-body');
  if (body) body.textContent = 'Reading the real tags of high-view GTA videos (may take ~30 seconds)...';
  try {
    await fetch('/api/seo/refresh', {method: 'POST'});
  } catch (e) {}
  await loadSeo();
}

async function autoUploadTop() {
  let plan;
  try {
    const r = await fetch('/api/upload-plan');
    plan = await r.json();
  } catch (e) {
    alert('Could not build the upload plan: ' + e);
    return;
  }
  if (!plan.selected || !plan.selected.length) {
    alert(`Nothing to upload right now.

Rank floor: ${plan.floor}/10
Eligible clips: ${plan.eligible}
Below floor: ${plan.skipped_below_floor}
Already uploaded: ${plan.skipped_uploaded}`);
    return;
  }
  const list = plan.selected.map(c => '  ' + c.score + '/10 - ' + c.title).join(String.fromCharCode(10));
  const ok = confirm(`Upload the top ${plan.selected.length} ranked clips to YouTube?

${list}

Rank floor: ${plan.floor}/10 | Eligible: ${plan.eligible} | Below floor: ${plan.skipped_below_floor} | Already uploaded: ${plan.skipped_uploaded}`);
  if (!ok) return;
  try {
    const r = await fetch('/api/upload-top', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({n: plan.limit})
    });
    const d = await r.json();
    if (!d.ok) {
      alert(d.error || 'Upload could not start.');
      return;
    }
    await pollUploadStatus();
    const panel = document.getElementById('upload-progress-panel');
    if (panel) panel.scrollIntoView({behavior: 'smooth', block: 'nearest'});
    setTimeout(fetchClips, 4000);
  } catch (e) {
    alert('Upload request failed: ' + e);
  }
}

async function loadMemory() {
  try {
    const r = await fetch('/api/memory');
    const m = await r.json();
    const cats = (m.top_categories || []).map(c => `${esc(c.id)} (${c.weight})`).join(', ') || 'learning...';
    const tags = (m.top_hashtags || []).slice(0, 6).join(' ') || 'no hashtags yet';
    const outcomes = m.outcomes || {viral: 0, flop: 0};
    document.getElementById('memory-body').innerHTML = `
      <div>Learned clips: <strong>${esc(m.clips || 0)}</strong></div>
      <div>Marked viral: ${esc(outcomes.viral || 0)} | flops: ${esc(outcomes.flop || 0)}</div>
      <div style="margin-top:6px">Best types: ${cats}</div>
      <div style="margin-top:6px" class="trend-tags"><span>${esc(tags)}</span></div>`;
    const lessons = (m.lessons || []).map(l =>
      `<div style="border-bottom:1px solid var(--border);padding:8px 0">
        <div><strong>${esc(l.title || 'Untitled')}</strong> <span style="color:var(--muted)">${esc(l.score)}/10 &middot; ${esc(l.outcome)} &middot; ${esc(l.category)}</span></div>
        <div>${esc(l.lesson)}</div>
      </div>`
    ).join('');
    document.getElementById('memory-lessons').innerHTML = lessons || '<div>No lessons yet. Feedback an uploaded clip to teach the AI.</div>';
  } catch (e) {
    document.getElementById('memory-body').textContent = 'Memory unavailable: ' + e;
  }
}

function openMemory() {
  loadMemory();
  document.getElementById('memory-modal').classList.add('open');
}

(async () => {
  try { looks = await (await fetch('/api/looks')).json(); } catch (e) { looks = []; }
  try { categories = await (await fetch('/api/categories')).json(); } catch (e) { categories = []; }
  fetchStatus();
  fetchClips();
  pollUploadStatus();
  loadTrends();
  loadSeo();
  loadMemory();
  loadStorage();
  setInterval(fetchStatus, 500);
  setInterval(fetchClips, 3000);
  setInterval(pollUploadStatus, 1000);
})();
</script>
</body>
</html>
"""


def _run_cleanup(cfg: dict[str, Any]) -> dict[str, Any]:
    """Delete clips past the retention window (safe: never raises)."""
    storage = cfg.get("storage", {})
    days = int(storage.get("clip_retention_days", 7))
    keep_uploaded = bool(storage.get("keep_uploaded_clips", True))
    try:
        return cleanup_clips(retention_days=days, keep_uploaded=keep_uploaded)
    except Exception as exc:
        logger.warning("Auto-cleanup failed: %s", exc)
        return {"deleted_records": 0, "archived_uploaded": 0, "files_removed": 0}


def _start_cleanup_thread(cfg: dict[str, Any]) -> None:
    """Re-run cleanup every `storage.cleanup_interval_hours` while the app is open."""
    interval_hours = float(cfg.get("storage", {}).get("cleanup_interval_hours", 6)) or 6.0
    interval = max(300.0, interval_hours * 3600.0)

    def loop() -> None:
        while True:
            time.sleep(interval)
            _run_cleanup(cfg)
            try:
                sync_uploaded_clip_stats(cfg)
            except Exception as exc:
                logger.debug("Periodic analytics sync skipped: %s", exc)

    thread = threading.Thread(target=loop, name="clip-cleanup", daemon=True)
    thread.start()
    logger.info("Auto-delete active: clips older than %d days, checked every %.1f h.",
                int(cfg.get("storage", {}).get("clip_retention_days", 7)), interval_hours)


def _recover_interrupted_clips() -> None:
    """Recover clips left in an active state when the app stopped unexpectedly."""
    stuck_states = ("listening", "understanding", "rendering", "remembering", "queued", "uploading")
    recovered = 0
    marked_failed = 0
    for clip in list_clips():
        if clip.get("status") not in stuck_states:
            continue
        cid = str(clip.get("id") or "")
        out_p = str(clip.get("output_path") or "")
        if out_p and Path(out_p).exists() and Path(out_p).stat().st_size > 0:
            update_clip(cid, {"status": "ready", "error": ""})
            recovered += 1
        else:
            update_clip(cid, {"status": "failed", "error": "Interrupted when app stopped. Click Retry or Remove."})
            marked_failed += 1
    if recovered or marked_failed:
        logger.info("Startup clip recovery: %d restored to ready, %d interrupted marked failed.", recovered, marked_failed)


def start_server() -> None:
    """Start OBS bridge, triggers, and local HTTP review server on 127.0.0.1:8770."""
    setup_logging()
    cfg = load_config()
    migrate_clips()
    try:
        rewritten = normalize_existing_titles(cfg)
        if rewritten:
            logger.info("Title uniqueness: rewrote %d clashing title(s).", len(rewritten))
        assigned = assign_missing_times(list_clips())
        if assigned:
            logger.info("Upload timing: assigned %d unique IST slot(s).", len(assigned))
    except Exception as exc:
        logger.warning("Title/timing normalisation skipped: %s", exc)
    _recover_interrupted_clips()
    try:
        rerank_legacy(cfg)
    except Exception as exc:
        logger.warning("Legacy re-rank skipped: %s", exc)
    _run_cleanup(cfg)
    _start_cleanup_thread(cfg)
    render_upload_markdown()
    game_name = cfg.get("stream", {}).get("game_name", "GTA 6")

    # Warm the SEO tag cache in the background so the first live clip is not
    # stuck waiting on YouTube metadata research.
    def _warm_seo() -> None:
        try:
            profile = get_seo_profile(game_name, cfg)
            logger.info(
                "SEO tag profile ready: %d tags from %d high-view videos.",
                len(profile.get("top_tags", [])),
                int(profile.get("videos_analyzed", 0) or 0),
            )
        except Exception as exc:
            logger.warning("SEO tag warm-up skipped: %s", exc)

    threading.Thread(target=_warm_seo, daemon=True, name="seo-warmup").start()

    _keep_windows_awake(True)

    obs: OBSBridge | None = None
    triggers: TriggerEngine | None = None

    def on_moment(moment: dict[str, Any]) -> None:
        if obs is not None:
            handle_live_moment(moment, obs, cfg)

    triggers = TriggerEngine(cfg, on_moment=on_moment)
    obs = OBSBridge(cfg, on_mic_db=triggers.feed_mic_db)
    obs.connect()
    obs.start_watchdog()
    triggers.start_chat_watcher()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, data: Any, status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send_file(self, fpath: Path) -> None:
            """Stream a file with HTTP Range support so <video> can play/seek."""
            size = fpath.stat().st_size
            ctype, _ = mimetypes.guess_type(str(fpath))
            ctype = ctype or "application/octet-stream"
            start = 0
            end = size - 1
            partial = False
            range_header = self.headers.get("Range", "")
            if range_header.startswith("bytes="):
                try:
                    spec = range_header.split("=", 1)[1].split(",", 1)[0].strip()
                    if "-" in spec:
                        raw_start, raw_end = spec.split("-", 1)
                        start = int(raw_start) if raw_start.strip() else 0
                        end = int(raw_end) if raw_end.strip() else size - 1
                        start = max(0, start)
                        end = min(size - 1, end)
                        partial = True
                except ValueError:
                    start, end, partial = 0, size - 1, False
            if start > end or start >= size:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            length = end - start + 1
            try:
                if partial:
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                else:
                    self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(length))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                with open(fpath, "rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                return {}

        def do_HEAD(self) -> None:
            path = urlparse(self.path).path
            if path.startswith("/media/"):
                fname = Path(path.removeprefix("/media/")).name
                fpath = CLIPS_DIR / fname
                if not fpath.exists():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype, _ = mimetypes.guess_type(str(fpath))
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(fpath.stat().st_size))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                return
            self.do_GET()

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/status":
                clips = list_clips()
                active = next(
                    (
                        c["status"]
                        for c in clips
                        if c["status"] in ("remembering", "listening", "understanding", "rendering", "uploading")
                    ),
                    "Watching",
                )
                res = obs.get_video_resolution() if obs else None
                res_text = f"{res['base_width']}x{res['base_height']}" if res else None
                out_text = f"{res['output_width']}x{res['output_height']}" if res else None
                mismatch = bool(
                    res
                    and res["output_width"] > 0
                    and res["output_height"] > 0
                    and res["output_height"] < res["base_height"]
                )
                self._send_json({
                    "obs_connected": obs.connected if obs else False,
                    "mic_found": obs.mic_found if obs else False,
                    "chat_connected": triggers.chat_connected if triggers else False,
                    "replay_buffer_active": obs.replay_buffer_active if obs else False,
                    "mic_db": triggers.current_mic_db if triggers else -90.0,
                    "shout_threshold_db": triggers.shout_threshold_db if triggers else -11.0,
                    "chat_rate": triggers.current_chat_rate if triggers else 0,
                    "chat_normal": triggers.normal_chat_rate if triggers else 0.0,
                    "obs_base_resolution": res_text,
                    "obs_output_resolution": out_text,
                    "obs_resolution_mismatch": mismatch,
                    "activity": active,
                })
                return

            if path == "/api/clips":
                self._send_json(annotate_parts(list_clips()))
                return

            if path == "/api/looks":
                self._send_json(list_looks())
                return

            if path == "/api/categories":
                self._send_json(list_categories())
                return

            if path == "/api/trends":
                trend = get_trending_context(game_name, cfg)
                payload = trend_summary(trend)
                payload["prompt_context"] = context_for_prompt(trend)
                self._send_json(payload)
                return

            if path == "/api/storage":
                storage = cfg.get("storage", {})
                self._send_json(
                    {
                        "retention_days": int(storage.get("clip_retention_days", 7)),
                        "cleanup_interval_hours": float(storage.get("cleanup_interval_hours", 6)),
                        "keep_uploaded_clips": bool(storage.get("keep_uploaded_clips", True)),
                        "total_clips": len(list_clips()),
                    }
                )
                return

            if path == "/api/seo-tags":
                profile = get_seo_profile(game_name, cfg)
                payload = seo_summary(profile)
                payload["prompt_context"] = seo_context_for_prompt(profile)
                self._send_json(payload)
                return

            if path == "/api/upload-plan":
                self._send_json(build_upload_plan(cfg))
                return

            if path == "/api/upload-status":
                self._send_json(upload_status.snapshot())
                return

            if path == "/api/memory":
                payload = memory_stats()
                payload["prompt_context"] = build_memory_context()
                self._send_json(payload)
                return

            if path == "/uploads.md":
                md_path = render_upload_markdown()
                if md_path.exists() and md_path == UPLOADS_MD_PATH:
                    self._send_bytes(md_path.read_bytes(), "text/markdown; charset=utf-8")
                    return
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            if path.startswith("/api/clips/") and path.endswith("/raw-frame"):
                parts = path.strip("/").split("/")
                if len(parts) == 4:
                    clip = get_clip(parts[2])
                    if clip:
                        jpg = _ensure_raw_frame(parts[2], clip)
                        if jpg:
                            self._send_bytes(jpg.read_bytes(), "image/jpeg")
                            return
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            if path.startswith("/media/"):
                fname = Path(path.removeprefix("/media/")).name
                fpath = CLIPS_DIR / fname
                if not fpath.exists():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._send_file(fpath)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/clip-now":
                if triggers:
                    triggers.trigger_hotkey("manual")
                self._send_json({"ok": True})
                return

            if path == "/api/process-vod":
                body = self._read_json()
                src = str(body.get("source", "")).strip()
                if src:
                    threading.Thread(target=process_old_stream, args=(src, cfg), daemon=True).start()
                self._send_json({"ok": True})
                return

            if path == "/api/seo/refresh":
                profile = get_seo_profile(game_name, cfg, force=True)
                payload = seo_summary(profile)
                payload["ok"] = True
                payload["prompt_context"] = seo_context_for_prompt(profile)
                self._send_json(payload)
                return

            if path == "/api/upload-status/reset":
                upload_status.reset()
                self._send_json({"ok": True})
                return

            if path == "/api/obs/fix-resolution":
                if not obs:
                    self._send_json({"ok": False, "error": "OBS is not connected."}, status=409)
                    return
                try:
                    res = obs.set_output_resolution()
                    self._send_json(
                        {
                            "ok": True,
                            "output": f"{res['output_width']}x{res['output_height']}",
                            "base": f"{res['base_width']}x{res['base_height']}",
                        }
                    )
                except Exception as exc:
                    logger.warning("Could not raise OBS output resolution: %s", exc)
                    self._send_json({"ok": False, "error": str(exc)}, status=409)
                return

            if path == "/api/analytics/sync":
                try:
                    res = sync_uploaded_clip_stats(cfg)
                    self._send_json(res)
                except Exception as exc:
                    logger.warning("YouTube analytics sync failed: %s", exc)
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                return

            if path == "/api/upload-top":
                if upload_status.snapshot().get("active"):
                    self._send_json({"ok": False, "error": "An upload is already in progress."}, status=409)
                    return
                body = self._read_json()
                limit = body.get("n")
                try:
                    limit_int = int(limit) if limit not in (None, "", 0) else None
                except (TypeError, ValueError):
                    limit_int = None
                plan = build_upload_plan(cfg, limit=limit_int)
                if bool(body.get("dry_run", False)):
                    self._send_json({"ok": True, "plan": plan, "dry_run": True})
                    return
                if not plan["selected"]:
                    self._send_json({"ok": False, "error": "No clip clears the upload floor right now.", "plan": plan})
                    return

                def _run_upload() -> None:
                    result = upload_ranked_clips(cfg, limit=limit_int)
                    logger.info(
                        "Manual auto-upload finished: %d uploaded, %d failed.",
                        len(result.get("uploaded", [])),
                        len(result.get("failed", [])),
                    )

                threading.Thread(target=_run_upload, daemon=True, name="upload-top").start()
                self._send_json({"ok": True, "started": True, "plan": plan})
                return

            if path == "/api/trends/refresh":
                trend = get_trending_context(game_name, cfg, force=True)
                payload = trend_summary(trend)
                payload["ok"] = True
                payload["prompt_context"] = context_for_prompt(trend)
                self._send_json(payload)
                return

            if path == "/api/clips/retry-failed":
                _VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts", ".flv"}
                queue: list[tuple[str, Path, bool]] = []
                for c in list_clips():
                    if c.get("status") != "failed":
                        continue
                    cid = str(c.get("id") or "")
                    raw_p = Path(str(c.get("raw_path") or ""))
                    if raw_p.suffix.lower() not in _VIDEO_EXTS:
                        alt = next((raw_p.with_suffix(ext) for ext in (".webm", ".mp4", ".mkv") if raw_p.with_suffix(ext).exists()), None)
                        if alt is not None:
                            raw_p = alt
                            update_clip(cid, {"raw_path": str(raw_p)})
                        else:
                            continue
                    if not raw_p.exists():
                        continue
                    has_caps = bool(c.get("captions"))
                    update_clip(cid, {"status": "rendering" if has_caps else "listening", "error": ""})
                    queue.append((cid, raw_p, has_caps))

                if not queue:
                    self._send_json({"ok": False, "error": "No failed clips have a valid video file on disk to retry. Click Clear Failed to remove them."})
                    return

                def _run_retry_queue() -> None:
                    for _id, _rp, _has_caps in queue:
                        try:
                            if _has_caps:
                                rerender_clip(_id, cfg, obs=obs)
                            else:
                                process_raw_clip(_id, _rp, cfg, obs=obs, auto_upload=False)
                        except Exception as exc:
                            logger.error("Retry failed for %s: %s", _id, exc)
                            update_clip(_id, {"status": "failed", "error": str(exc)})

                threading.Thread(target=_run_retry_queue, daemon=True, name="retry-failed-queue").start()
                self._send_json({"ok": True, "retrying": len(queue)})
                return

            if path == "/api/clips/clear-failed":
                removed = 0
                for c in list_clips():
                    if c.get("status") == "failed" and not c.get("output_path"):
                        if delete_clip(str(c.get("id") or "")):
                            removed += 1
                self._send_json({"ok": True, "deleted": removed})
                return

            if path == "/api/clips/delete-batch":
                body = self._read_json()
                raw_ids = body.get("ids") if isinstance(body, dict) else None
                if not isinstance(raw_ids, list):
                    self._send_json({"ok": False, "error": "ids must be a list."}, status=400)
                    return
                ids = [str(x).strip() for x in raw_ids if str(x).strip()]
                result = delete_clips(ids)
                logger.info(
                    "Bulk delete: %d clip(s) removed, %d missing.",
                    len(result["deleted"]),
                    len(result["missing"]),
                )
                self._send_json({
                    "ok": True,
                    "deleted": len(result["deleted"]),
                    "missing": result["missing"],
                })
                return

            if path.startswith("/api/clips/"):
                parts = path.strip("/").split("/")
                if len(parts) == 4:
                    clip_id, action = parts[2], parts[3]
                    body = self._read_json()
                    clip = get_clip(clip_id)
                    if not clip:
                        self._send_json({"ok": False, "error": "Clip not found."}, status=404)
                        return

                    if action == "rerender":
                        try:
                            updated = rerender_clip(
                                clip_id,
                                cfg,
                                trim_start=body.get("trim_start"),
                                trim_end=body.get("trim_end"),
                                captions=body.get("captions"),
                                look_id=body.get("look"),
                                obs=obs,
                                facecam=body.get("facecam"),
                                save_facecam_default=bool(body.get("save_facecam_default", False)),
                                facecam_zoom=body.get("facecam_zoom"),
                                category=body.get("category"),
                                gameplay=body.get("gameplay"),
                                save_gameplay_default=bool(body.get("save_gameplay_default", False)),
                                teaser_enabled=body.get("teaser_enabled"),
                                teaser_mode=body.get("teaser_mode"),
                                teaser_start=body.get("teaser_start"),
                                teaser_end=body.get("teaser_end"),
                                seamless_loop=body.get("seamless_loop"),
                                hook_text=body.get("hook_text"),
                            )
                            self._send_json(updated)
                        except Exception as exc:
                            logger.error("Re-render failed for %s: %s", clip_id, exc)
                            self._send_json({"ok": False, "error": str(exc)}, status=500)
                        return

                    if action == "force-viral":
                        try:
                            pack = build_viral_pack(clip, cfg)
                            updated = update_clip(
                                clip_id,
                                {
                                    "title": pack["title"],
                                    "description": pack["description"],
                                    "hashtags": pack["hashtags"],
                                    "tags": pack["tags"],
                                    "hook_text": pack["hook_text"],
                                    "best_upload_time": pack["best_upload_time"],
                                    "upload_tip": pack["upload_tip"],
                                    "seo_tags": pack["tags"],
                                    "viral_pack": pack,
                                    "viral_locked": False,
                                    "forced_viral_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                },
                            )
                            self._send_json({"ok": True, **(updated or {})})
                        except Exception as exc:
                            logger.error("Go Viral generation failed for %s: %s", clip_id, exc)
                            self._send_json({"ok": False, "error": str(exc)}, status=500)
                        return

                    if action == "reanalyze":
                        try:
                            updated = reanalyze_clip(clip_id, cfg)
                            self._send_json(updated or {})
                        except FileNotFoundError as exc:
                            self._send_json({"ok": False, "error": str(exc)}, status=400)
                        except Exception as exc:
                            logger.error("Re-analysis failed for %s: %s", clip_id, exc)
                            self._send_json({"ok": False, "error": str(exc)}, status=500)
                        return

                    if action == "approve":
                        self._send_json(update_clip(clip_id, {"approved": bool(body.get("approved"))}) or {})
                        return

                    if action == "detect-face":
                        jpg = _ensure_raw_frame(clip_id, clip)
                        if not jpg:
                            self._send_json({"ok": False, "error": "Raw frame not available yet."}, status=400)
                            return
                        box = detect_face_box(jpg)
                        if not box:
                            self._send_json(
                                {"ok": False, "error": "No face found in the frame. Use a preset or drag manually."},
                                status=200,
                            )
                            return
                        self._send_json({"ok": True, "box": box})
                        return

                    if action == "classify":
                        trigger_types = [
                            str(t.get("type", "")) for t in clip.get("triggers", []) if isinstance(t, dict)
                        ]
                        found = classify_clip(clip.get("captions", []), trigger_types)
                        updated = update_clip(
                            clip_id,
                            {
                                "category": found["category"],
                                "category_label": found["category_label"],
                                "category_tags": found["category_tags"],
                            },
                        )
                        self._send_json({"ok": True, **(updated or {})})
                        return

                    if action == "retry":
                        _VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts", ".flv"}
                        raw_p = Path(str(clip.get("raw_path") or ""))
                        if raw_p.suffix.lower() not in _VIDEO_EXTS:
                            alt = next((raw_p.with_suffix(ext) for ext in (".webm", ".mp4", ".mkv") if raw_p.with_suffix(ext).exists()), None)
                            if alt is not None:
                                raw_p = alt
                                update_clip(clip_id, {"raw_path": str(raw_p)})
                            else:
                                self._send_json({"ok": False, "error": "This clip only has an audio (.wav) file and no video stream. Click Remove or Clear Failed."}, status=400)
                                return
                        if not raw_p.exists():
                            self._send_json({"ok": False, "error": "Raw video file is missing on disk. Click Remove to clear this record."}, status=400)
                            return
                        has_caps = bool(clip.get("captions"))
                        update_clip(clip_id, {"status": "rendering" if has_caps else "listening", "error": ""})

                        def _do_single_retry() -> None:
                            try:
                                if has_caps:
                                    rerender_clip(clip_id, cfg, obs=obs)
                                else:
                                    process_raw_clip(clip_id, raw_p, cfg, obs=obs, auto_upload=False)
                            except Exception as exc:
                                logger.error("Retry failed for %s: %s", clip_id, exc)
                                update_clip(clip_id, {"status": "failed", "error": str(exc)})

                        threading.Thread(target=_do_single_retry, daemon=True, name=f"retry-{clip_id}").start()
                        self._send_json({"ok": True})
                        return

                    if action == "delete":
                        removed = delete_clip(clip_id)
                        if not removed:
                            self._send_json({"ok": False, "error": "Clip not found."}, status=404)
                            return
                        self._send_json({"ok": True, "deleted": clip_id})
                        return

                    if action == "feedback":
                        outcome = str(body.get("outcome", "viral"))
                        note = str(body.get("note", "")).strip()
                        record_feedback(clip, outcome, note)
                        self._send_json({"ok": True, "memory": memory_stats()})
                        return

                    if action == "update-pack":
                        title_val = str(body.get("title", clip.get("title", ""))).strip()[:100]
                        desc_val = str(body.get("description", clip.get("description", ""))).strip()[:4900]
                        raw_hash = str(body.get("hashtags", "")).replace(",", " ").split()
                        hashtags_val = [h if h.startswith("#") else f"#{h}" for h in raw_hash if h.strip()]
                        raw_tags = [t.strip() for t in str(body.get("tags", "")).split(",") if t.strip()]
                        tip_val = str(body.get("upload_tip", clip.get("upload_tip", ""))).strip()
                        time_val = str(body.get("best_upload_time", "")).strip() or best_time_for_clip(
                            dict(clip), set()
                        )
                        pack = dict(clip.get("viral_pack") or {})
                        pack.update({
                            "title": title_val,
                            "description": desc_val,
                            "hashtags": hashtags_val,
                            "tags": raw_tags,
                            "upload_tip": tip_val,
                            "best_upload_time": time_val,
                        })
                        updated = update_clip(clip_id, {
                            "title": title_val,
                            "description": desc_val,
                            "hashtags": hashtags_val,
                            "tags": raw_tags,
                            "upload_tip": tip_val,
                            "best_upload_time": time_val,
                            "viral_pack": pack,
                        })
                        self._send_json({"ok": True, **(updated or {})})
                        return

                    if action == "apply-thumbnail":
                        vid_id = str(clip.get("youtube_video_id") or "").strip()
                        if not vid_id:
                            self._send_json(
                                {"ok": False, "error": "Upload this clip first, then set its cover."},
                                status=400,
                            )
                            return
                        cover_file = cover_path_for(clip)
                        if cover_file is None:
                            self._send_json(
                                {"ok": False, "error": "No cover image yet. Generate 3 covers and pick one first."},
                                status=400,
                            )
                            return
                        res = set_video_thumbnail(vid_id, cover_file, cfg)
                        if res["ok"]:
                            update_clip(
                                clip_id,
                                {"thumbnail_status": "ok", "thumbnail_applied_at": int(time.time())},
                            )
                            self._send_json({"ok": True, "thumbnail_status": "ok"})
                        else:
                            update_clip(clip_id, {"thumbnail_status": f"error: {res['error']}"})
                            self._send_json({"ok": False, "error": res["error"]}, status=502)
                        return

                    if action == "generate-covers":
                        try:
                            covers = generate_cover_options(clip)
                            sel_cov = int(clip.get("selected_cover") or 1)
                            update_clip(clip_id, {"covers": covers, "selected_cover": sel_cov})
                            self._send_json({"ok": True, "covers": covers, "selected_cover": sel_cov})
                        except Exception as exc:
                            logger.error("Cover generation failed for %s: %s", clip_id, exc)
                            self._send_json({"ok": False, "error": str(exc)}, status=500)
                        return

                    if action == "select-cover":
                        idx = max(1, min(3, int(body.get("index", 1) or 1)))
                        update_clip(clip_id, {"selected_cover": idx})
                        self._send_json({"ok": True, "selected_cover": idx})
                        return

                    if action == "upload":
                        if not clip.get("output_path"):
                            self._send_json({"ok": False, "error": "Clip has no rendered MP4 yet."}, status=400)
                            return
                        if clip.get("youtube_video_id") or clip.get("youtube_status") == "uploaded":
                            self._send_json({"ok": False, "error": "This clip is already uploaded."}, status=400)
                            return
                        title_str = str(clip.get("title") or f"{game_name} Short {clip_id}")
                        queued = _enqueue_manual_upload(clip_id, title_str, cfg, game_name)
                        self._send_json({
                            "ok": True,
                            "queued": True,
                            "clip_id": clip_id,
                            "queue_depth": _queue_depth(),
                            **queued,
                        })
                        return

            self.send_error(HTTPStatus.NOT_FOUND)

    host = cfg.get("web", {}).get("host", "127.0.0.1")
    port = int(cfg.get("web", {}).get("port", 8770))
    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    logger.info("Review UI running at %s", url)
    if cfg.get("web", {}).get("open_browser", True):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _keep_windows_awake(False)
        if triggers:
            triggers.stop()
        if obs:
            obs.close()
        server.server_close()