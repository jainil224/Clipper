"""Live progress for YouTube uploads (single clip, queued clips and auto-upload top N).

One process-wide job is tracked at a time because the uploader is serialised by a
lock. Manual uploads add themselves to the running job with ``add_items`` instead
of being rejected, so the review UI can queue several clips and watch them drain
one by one. The UI polls snapshot() for which clip is uploading, how far it is,
how many are left and how long the rest will take.
"""

from __future__ import annotations

import threading
import time
from typing import Any

_LOCK = threading.Lock()
_KEEP_FINISHED_SECONDS = 600.0

_JOB: dict[str, Any] = {
    "active": False,
    "kind": "",
    "message": "",
    "started_at": 0.0,
    "finished_at": 0.0,
    "t0": 0.0,
    "items": [],
    "daily_cap_hit": False,
}


def _blank_item(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(item.get("id", "")),
        "title": str(item.get("title", "")),
        "bytes": int(item.get("bytes", 0) or 0),
        "sent": 0,
        "status": "pending",
        "video_id": "",
        "error": "",
    }


def begin(kind: str, items: list[dict[str, Any]], message: str = "") -> bool:
    """Start (or replace) the tracked job. Returns False if one is already running."""
    with _LOCK:
        if _JOB["active"]:
            return False
        now = time.time()
        _JOB.update(
            {
                "active": True,
                "kind": kind,
                "message": message,
                "started_at": now,
                "finished_at": 0.0,
                "t0": time.monotonic(),
                "items": [_blank_item(i) for i in items],
                "daily_cap_hit": False,
            }
        )
        return True


def add_items(kind: str, items: list[dict[str, Any]], message: str = "") -> dict[str, Any]:
    """Append clips to the tracked job, starting it when idle. Never refuses.

    Returns the queue position of the first item and whether a job had to be
    started, so the caller can tell the user "queued at #2" instantly.
    """
    with _LOCK:
        if not _JOB["active"]:
            now = time.time()
            _JOB.update(
                {
                    "active": True,
                    "kind": kind,
                    "message": message,
                    "started_at": now,
                    "finished_at": 0.0,
                    "t0": time.monotonic(),
                    "items": [_blank_item(i) for i in items],
                    "daily_cap_hit": False,
                }
            )
            return {"active": True, "started": True, "position": 1, "total": len(items), "added": len(items)}

        known = {str(item.get("id", "")) for item in _JOB["items"]}
        positions = {str(item.get("id", "")): idx + 1 for idx, item in enumerate(_JOB["items"])}
        first_position = len(_JOB["items"]) + 1
        added = 0
        for item in items:
            cid = str(item.get("id", ""))
            if not cid or cid in known:
                continue
            _JOB["items"].append(_blank_item(item))
            known.add(cid)
            added += 1
        if added:
            first_position = len(_JOB["items"]) - added + 1
        requested = str((items[0] if items else {}).get("id", ""))
        return {
            "active": True,
            "started": False,
            "position": positions.get(requested, first_position),
            "already_queued": added == 0,
            "total": len(_JOB["items"]),
            "added": added,
        }


def active_kind() -> str:
    """Kind of the running job ('' when idle)."""
    with _LOCK:
        return str(_JOB["kind"]) if _JOB["active"] else ""


def _find(clip_id: str) -> dict[str, Any] | None:
    for item in _JOB["items"]:
        if item["id"] == clip_id:
            return item
    return None


def item_started(clip_id: str) -> None:
    with _LOCK:
        item = _find(clip_id)
        if item:
            item["status"] = "uploading"


def progress(clip_id: str, sent: int, total: int) -> None:
    """Called for every 1 MB chunk so the percent moves in real time."""
    with _LOCK:
        item = _find(clip_id)
        if not item:
            return
        item["status"] = "uploading"
        item["sent"] = max(0, min(int(sent), int(total) if total else int(sent)))
        if total and item["bytes"] != int(total):
            item["bytes"] = int(total)


def item_done(clip_id: str, video_id: str = "") -> None:
    with _LOCK:
        item = _find(clip_id)
        if not item:
            return
        item["status"] = "done"
        item["video_id"] = str(video_id or "")
        item["sent"] = item["bytes"]


def item_failed(clip_id: str, error: str) -> None:
    with _LOCK:
        item = _find(clip_id)
        if not item:
            return
        item["status"] = "failed"
        item["error"] = str(error or "Unknown error")


def finish(message: str = "", daily_cap_hit: bool = False) -> None:
    with _LOCK:
        _JOB["active"] = False
        _JOB["finished_at"] = time.time()
        _JOB["message"] = message
        _JOB["daily_cap_hit"] = bool(daily_cap_hit)


def snapshot() -> dict[str, Any]:
    """Everything the UI needs in one small JSON payload."""
    with _LOCK:
        items = [dict(i) for i in _JOB["items"]]
        active = bool(_JOB["active"])
        kind = _JOB["kind"]
        message = _JOB["message"]
        started_at = float(_JOB["started_at"] or 0.0)
        finished_at = float(_JOB["finished_at"] or 0.0)
        t0 = float(_JOB["t0"] or 0.0)
        daily_cap_hit = bool(_JOB["daily_cap_hit"])

    total = len(items)
    uploaded = sum(1 for i in items if i["status"] == "done")
    failed = sum(1 for i in items if i["status"] == "failed")
    pending = sum(1 for i in items if i["status"] == "pending")
    bytes_total = sum(i["bytes"] for i in items)
    bytes_done = sum(i["sent"] for i in items)

    if bytes_total > 0:
        percent = bytes_done / bytes_total * 100.0
    elif total:
        percent = (uploaded + failed) / total * 100.0
    else:
        percent = 0.0
    percent = max(0.0, min(100.0, percent))

    if active and t0:
        elapsed = max(0.0, time.monotonic() - t0)
    elif finished_at and started_at:
        elapsed = max(0.0, finished_at - started_at)
    else:
        elapsed = 0.0

    speed_mbps = 0.0
    eta_seconds: float | None = None
    if elapsed > 0.5 and bytes_done > 0:
        speed_bps = bytes_done / elapsed
        speed_mbps = speed_bps * 8.0 / 1_000_000.0
        if active and bytes_total > bytes_done and speed_bps > 0:
            eta_seconds = (bytes_total - bytes_done) / speed_bps

    current = next((i for i in items if i["status"] == "uploading"), None)
    current_out = None
    if current:
        pct = (current["sent"] / current["bytes"] * 100.0) if current["bytes"] else 0.0
        current_out = {
            "id": current["id"],
            "title": current["title"],
            "percent": round(pct, 1),
            "sent": current["sent"],
            "bytes": current["bytes"],
        }

    return {
        "active": active,
        "kind": kind,
        "message": message,
        "started_at": started_at,
        "finished_at": finished_at,
        "total": total,
        "uploaded": uploaded,
        "failed": failed,
        "pending": pending,
        "percent": round(percent, 1),
        "bytes_total": bytes_total,
        "bytes_done": bytes_done,
        "elapsed_seconds": round(elapsed, 1),
        "eta_seconds": round(eta_seconds, 1) if eta_seconds is not None else None,
        "speed_mbps": round(speed_mbps, 2),
        "current": current_out,
        "daily_cap_hit": daily_cap_hit,
        "items": [
            {
                "id": i["id"],
                "title": i["title"],
                "status": i["status"],
                "percent": round((i["sent"] / i["bytes"] * 100.0) if i["bytes"] else 0.0, 1),
                "video_id": i["video_id"],
                "error": i["error"],
            }
            for i in items
        ],
    }


def reset() -> None:
    """Clear the job so the panel disappears immediately."""
    with _LOCK:
        _JOB.update(
            {
                "active": False,
                "kind": "",
                "message": "",
                "started_at": 0.0,
                "finished_at": 0.0,
                "t0": 0.0,
                "items": [],
                "daily_cap_hit": False,
            }
        )


def is_stale(now: float | None = None) -> bool:
    """True when a finished job is old enough to forget about."""
    with _LOCK:
        finished = float(_JOB["finished_at"] or 0.0)
        active = bool(_JOB["active"])
    if active or not finished:
        return False
    return (now or time.time()) - finished > _KEEP_FINISHED_SECONDS