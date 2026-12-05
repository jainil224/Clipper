"""Thread-safe clip metadata store and redacted logger."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import CLIPS_DIR, DB_PATH, LOGS_DIR, RAW_DIR, UPLOADS_MD_PATH, ensure_dirs

_LOCK = threading.Lock()


def setup_logging() -> logging.Logger:
    """Configure console and rotating file logging without exposing secrets."""
    ensure_dirs()
    logger = logging.getLogger("clipper")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(LOGS_DIR / "clipper.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def _read_all_unlocked() -> list[dict[str, Any]]:
    if not DB_PATH.exists():
        return []
    try:
        data = json.loads(DB_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_all_unlocked(items: list[dict[str, Any]]) -> None:
    ensure_dirs()
    tmp = DB_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(DB_PATH)


def list_clips() -> list[dict[str, Any]]:
    """Return all clips sorted newest first."""
    with _LOCK:
        items = _read_all_unlocked()
    return sorted(items, key=lambda x: x.get("created_at", ""), reverse=True)


def _clip_sort_ts(clip: dict[str, Any]) -> float:
    """Best-effort timestamp used to order clips inside a source-video batch."""
    created = clip.get("created_at")
    if created:
        try:
            return datetime.fromisoformat(str(created)).timestamp()
        except (TypeError, ValueError):
            pass
    cid = str(clip.get("id") or "")
    if cid.startswith("vod_"):
        parts = cid.split("_")
        if len(parts) >= 2 and parts[1].isdigit():
            return float(parts[1])
    return 0.0


def _is_vod_clip(clip: dict[str, Any]) -> bool:
    cid = str(clip.get("id") or "")
    return bool(clip.get("source_batch")) or cid.startswith("vod_")


def annotate_parts(clips: list[dict[str, Any]], gap_minutes: float = 120.0) -> list[dict[str, Any]]:
    """Tag each clip with the source video it came from (Part 1, Part 2, ...)."""
    if not clips:
        return clips
    vod = [c for c in clips if _is_vod_clip(c)]
    manual = [c for c in clips if not _is_vod_clip(c)]
    groups: list[tuple[float, list[dict[str, Any]]]] = []
    batches: dict[str, list[dict[str, Any]]] = {}
    for clip in vod:
        batch = str(clip.get("source_batch") or "").strip()
        if batch:
            batches.setdefault(batch, []).append(clip)
    for items in batches.values():
        groups.append((min(_clip_sort_ts(c) for c in items), items))
    gap_seconds = max(1.0, gap_minutes) * 60.0
    legacy = sorted(
        (c for c in vod if not str(c.get("source_batch") or "").strip()),
        key=_clip_sort_ts,
    )
    current: list[dict[str, Any]] = []
    last_ts: float | None = None
    for clip in legacy:
        ts = _clip_sort_ts(clip)
        if last_ts is not None and (ts - last_ts) > gap_seconds:
            groups.append((_clip_sort_ts(current[0]), current))
            current = []
        current.append(clip)
        last_ts = ts
    if current:
        groups.append((_clip_sort_ts(current[0]), current))
    groups.sort(key=lambda item: item[0])
    for index, (_ts, items) in enumerate(groups, start=1):
        for clip in items:
            clip["part_index"] = index
            clip["part_label"] = f"Part {index}"
            clip["part_key"] = f"part_{index}"
    for clip in manual:
        clip["part_index"] = 0
        clip["part_label"] = "Manual"
        clip["part_key"] = "manual"
    return clips


def get_clip(clip_id: str) -> dict[str, Any] | None:
    """Fetch a single clip by ID."""
    with _LOCK:
        for item in _read_all_unlocked():
            if item.get("id") == clip_id:
                return item
    return None


def create_clip(record: dict[str, Any]) -> dict[str, Any]:
    """Create a new clip record and persist it."""
    clip_id = record.get("id") or uuid.uuid4().hex[:10]
    now = datetime.now(timezone.utc).isoformat()
    full = {
        "id": clip_id,
        "created_at": now,
        "status": "queued",
        "score": 0,
        "title": "",
        "hashtags": [],
        "mood": "",
        "triggers": [],
        "captions": [],
        "look": "neon_hype",
        "raw_path": "",
        "output_path": "",
        "trim_start": 0.0,
        "trim_end": 0.0,
        "youtube_status": "pending",
        "youtube_video_id": "",
        "youtube_uploaded_at_ts": 0,
        "uploaded_markdown": "",
        "approved": None,
        "error": "",
        "category": "other",
        "category_label": "Other",
        "category_tags": [],
        "viral_pack": None,
        "viral_locked": True,
        "facecam": None,
        "facecam_zoom": 1.0,
        "teaser_enabled": False,
        "teaser_mode": "",
        "teaser_start": 0.0,
        "teaser_end": 0.0,
        "teaser_source": "",
        "teaser_confidence": 0.0,
        "seamless_loop": True,
        "covers": [],
        "selected_cover": 0,
        "thumbnail_status": "",
        "thumbnail_applied_at": 0,
        "best_upload_time": "",
        "trend_fetched_at": "",
        "trend_hashtags": [],
        **record,
    }
    with _LOCK:
        items = _read_all_unlocked()
        items.append(full)
        _write_all_unlocked(items)
    return full


def update_clip(clip_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
    """Update fields on an existing clip record."""
    with _LOCK:
        items = _read_all_unlocked()
        for idx, item in enumerate(items):
            if item.get("id") == clip_id:
                item.update(patch)
                item["updated_at"] = datetime.now(timezone.utc).isoformat()
                items[idx] = item
                _write_all_unlocked(items)
                return item
    return None


def migrate_clips() -> int:
    """Backfill new schema fields on clips created before the v2 upgrade.

    Runs on every start; only writes when something actually changed, so old
    uploads (3 already-uploaded clips) get the category, viral-pack, facecam and
    uploaded-marker fields the review UI now expects.
    """
    defaults = {
        "category": "other",
        "category_label": "Other",
        "category_tags": [],
        "viral_pack": None,
        "viral_locked": True,
        "facecam": None,
        "facecam_zoom": 1.0,
        "teaser_enabled": False,
        "teaser_mode": "",
        "teaser_start": 0.0,
        "teaser_end": 0.0,
        "teaser_source": "",
        "teaser_confidence": 0.0,
        "thumbnail_status": "",
        "thumbnail_applied_at": 0,
        "best_upload_time": "",
        "trend_fetched_at": "",
        "trend_hashtags": [],
        "analysis": None,
        "viral_index": 0.0,
        "rubric_score": 0.0,
        "signal_score": 0.0,
        "rank_note": "",
        "model_score": 0,
        "rank_demoted": False,
        "uploaded_markdown": "",
        "youtube_uploaded_at_ts": 0,
        "youtube_video_id": "",
    }
    touched = 0
    with _LOCK:
        items = _read_all_unlocked()
        for clip in items:
            changed = False
            for key, default in defaults.items():
                if key not in clip:
                    clip[key] = default
                    changed = True
            if clip.get("youtube_status") == "uploaded" and not clip.get("uploaded_markdown"):
                vid = str(clip.get("youtube_video_id", "") or "")
                clip["uploaded_markdown"] = f"**UPLOADED** - https://youtu.be/{vid}" if vid else "**UPLOADED**"
                changed = True
            if clip.get("youtube_status") == "uploaded" and not clip.get("youtube_uploaded_at_ts"):
                try:
                    stamp = datetime.fromisoformat(str(clip.get("created_at", "")))
                    clip["youtube_uploaded_at_ts"] = stamp.timestamp()
                except Exception:
                    clip["youtube_uploaded_at_ts"] = 0
                changed = True
            if changed:
                touched += 1
        if touched:
            _write_all_unlocked(items)
    if touched:
        logger = logging.getLogger("clipper")
        logger.info("Migrated %d stored clip(s) to the v2 schema.", touched)
    return touched


def count_recent_uploads(hours: int = 24) -> int:
    """Count automatic YouTube uploads in the last N hours."""
    cutoff = datetime.now(timezone.utc).timestamp() - hours * 3600
    count = 0
    with _LOCK:
        for item in _read_all_unlocked():
            ts = item.get("youtube_uploaded_at_ts", 0)
            if item.get("youtube_status") == "uploaded" and ts >= cutoff:
                count += 1
    return count

def cover_path_for(clip: dict[str, Any] | None) -> Path | None:
    """Return the cover file chosen for a clip: selected cover first, then any existing one."""
    if not clip:
        return None
    covers = clip.get("covers") or []
    if not isinstance(covers, list):
        return None
    try:
        selected = int(clip.get("selected_cover") or 0)
    except (TypeError, ValueError):
        selected = 0
    ordered: list[dict[str, Any]] = []
    for cover in covers:
        if not isinstance(cover, dict):
            continue
        try:
            is_selected = int(cover.get("index", 0)) == selected
        except (TypeError, ValueError):
            is_selected = False
        if is_selected:
            ordered.insert(0, cover)
        else:
            ordered.append(cover)
    for cover in ordered:
        raw = str(cover.get("path") or "")
        if not raw:
            continue
        path = Path(raw)
        if path.exists():
            return path
    return None


def mark_uploaded(clip_id: str, video_id: str) -> dict[str, Any] | None:
    """Mark a clip as uploaded and refresh the human-readable upload index."""
    markdown = f"**UPLOADED** - https://youtu.be/{video_id}"
    updated = update_clip(
        clip_id,
        {
            "youtube_status": "uploaded",
            "youtube_video_id": video_id,
            "youtube_uploaded_at_ts": datetime.now(timezone.utc).timestamp(),
            "uploaded_markdown": markdown,
            "error": "",
        },
    )
    render_upload_markdown()
    return updated


def _md_cell(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ").strip()


def render_upload_markdown() -> Path:
    """Write data/UPLOADED.md so the creator can see every already-uploaded clip."""
    ensure_dirs()
    uploaded = [
        clip
        for clip in list_clips()
        if clip.get("youtube_status") == "uploaded" or clip.get("youtube_video_id")
    ]
    uploaded.sort(key=lambda c: float(c.get("youtube_uploaded_at_ts", 0) or 0), reverse=True)
    lines = [
        "# Uploaded Shorts",
        "",
        f"Updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | Total: {len(uploaded)}",
        "",
        "| # | Score | Title | Category | Link | Uploaded |",
        "|---|---|---|---|---|---|",
    ]
    for idx, clip in enumerate(uploaded, start=1):
        vid = str(clip.get("youtube_video_id", ""))
        link = f"[Watch](https://youtu.be/{vid})" if vid else "not uploaded"
        ts = float(clip.get("youtube_uploaded_at_ts", 0) or 0)
        when = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M") if ts else ""
        lines.append(
            f"| {idx} | {int(clip.get('score', 0) or 0)}/10 | {_md_cell(clip.get('title'))} | "
            f"{_md_cell(clip.get('category_label') or clip.get('category'))} | {link} | {when} |"
        )
    if not uploaded:
        lines.append("| - | - | No uploads yet | - | - | - |")
    UPLOADS_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return UPLOADS_MD_PATH


def _created_ts(clip: dict[str, Any]) -> float:
    """Parse a clip's created_at ISO stamp into epoch seconds (0 when unknown)."""
    try:
        return datetime.fromisoformat(str(clip.get("created_at", ""))).timestamp()
    except Exception:
        return 0.0


def clip_file_paths(clip: dict[str, Any]) -> list[Path]:
    """Every local file that belongs to one clip, inside the project only."""
    clip_id = str(clip.get("id", "")).strip()
    if not clip_id:
        return []
    paths: list[Path] = []

    output = str(clip.get("output_path", "") or "").strip()
    if output:
        try:
            out_path = Path(output).resolve()
            if CLIPS_DIR.resolve() in out_path.parents:
                paths.append(out_path)
        except OSError:
            pass

    for name in (f"{clip_id}.mp4", f"{clip_id}.ass", f"{clip_id}_raw.jpg"):
        candidate = CLIPS_DIR / name
        if candidate.exists():
            paths.append(candidate)

    raw = str(clip.get("raw_path", "") or "").strip()
    if raw:
        try:
            raw_path = Path(raw).resolve()
            # Only delete a raw file that was cut for this exact clip.
            if raw_path.parent == RAW_DIR.resolve() and raw_path.stem == clip_id:
                paths.append(raw_path)
        except OSError:
            pass

    unique: dict[str, Path] = {}
    for path in paths:
        if path.exists() and path.is_file():
            unique[str(path)] = path
    return list(unique.values())


def _remove_files(paths: list[Path]) -> int:
    removed = 0
    for path in paths:
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def delete_clip(clip_id: str) -> dict[str, Any] | None:
    """Delete one clip record and all of its local files."""
    removed_clip: dict[str, Any] | None = None
    with _LOCK:
        items = _read_all_unlocked()
        keep: list[dict[str, Any]] = []
        for clip in items:
            if str(clip.get("id")) == str(clip_id):
                removed_clip = clip
            else:
                keep.append(clip)
        if removed_clip is not None:
            _write_all_unlocked(keep)

    if removed_clip is None:
        return None

    deleted_files = _remove_files(clip_file_paths(removed_clip))
    render_upload_markdown()
    logging.getLogger("clipper").info(
        "Deleted clip %s (%d local file(s) removed).", clip_id, deleted_files
    )
    return removed_clip


def delete_clips(clip_ids: list[str]) -> dict[str, Any]:
    """Delete several clips in one pass (a single clips.json rewrite).

    Returns the ids that were actually removed plus any ids that no longer exist.
    Only local files are touched - YouTube videos are never affected.
    """
    wanted = {str(c).strip() for c in clip_ids if str(c).strip()}
    if not wanted:
        return {"deleted": [], "missing": []}

    removed: list[dict[str, Any]] = []
    with _LOCK:
        items = _read_all_unlocked()
        keep: list[dict[str, Any]] = []
        for clip in items:
            if str(clip.get("id")) in wanted:
                removed.append(clip)
            else:
                keep.append(clip)
        if removed:
            _write_all_unlocked(keep)

    removed_ids = [str(c.get("id")) for c in removed]
    removed_set = set(removed_ids)
    missing = sorted(wanted - removed_set)

    files = 0
    for clip in removed:
        files += _remove_files(clip_file_paths(clip))
    if removed:
        render_upload_markdown()
        logging.getLogger("clipper").info(
            "Bulk-deleted %d clip(s) (%d local file(s) removed).", len(removed), files
        )
    return {"deleted": removed_ids, "missing": missing}


def cleanup_clips(retention_days: int = 7, keep_uploaded: bool = True) -> dict[str, Any]:
    """Auto-delete clips older than the retention window.

    - Un-uploaded clips: record and files are deleted.
    - Uploaded clips: the YouTube record and link stay, local files are purged
      and the clip is marked "archived" so history never disappears.
    """
    days = max(1, int(retention_days))
    cutoff = time.time() - days * 86400
    deleted_records = 0
    purged_files = 0
    archived = 0
    kept: list[dict[str, Any]] = []

    with _LOCK:
        for clip in _read_all_unlocked():
            created = _created_ts(clip)
            if created <= 0 or created > cutoff:
                kept.append(clip)
                continue

            uploaded = bool(clip.get("youtube_video_id")) or clip.get("youtube_status") == "uploaded"
            files = clip_file_paths(clip)
            if uploaded and keep_uploaded:
                purged_files += _remove_files(files)
                clip["output_path"] = ""
                clip["status"] = "archived"
                clip["local_files_purged_at"] = datetime.now(timezone.utc).isoformat()
                kept.append(clip)
                archived += 1
            else:
                purged_files += _remove_files(files)
                deleted_records += 1

        changed = deleted_records or archived or purged_files
        if changed:
            _write_all_unlocked(kept)

    if changed:
        render_upload_markdown()
        logging.getLogger("clipper").info(
            "Auto-cleanup (%d days): %d record(s) deleted, %d uploaded clip(s) archived, %d file(s) removed.",
            days,
            deleted_records,
            archived,
            purged_files,
        )
    return {
        "retention_days": days,
        "deleted_records": deleted_records,
        "archived_uploaded": archived,
        "files_removed": purged_files,
        "remaining": len(kept),
    }

