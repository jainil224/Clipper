"""Real-time YouTube Analytics feedback loop (Plan 7).

Fetches view, like, and comment counts for uploaded Shorts via the YouTube
Data API v3 and feeds proven viral/flop outcomes into viral_memory.py.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from .store import list_clips, update_clip
from .viral_memory import record_feedback
from .youtube_upload import TOKEN_FILE, check_youtube_auth

logger = logging.getLogger("clipper")


def _parse_iso(ts: str) -> float | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _build_session() -> Any:
    ok, msg = check_youtube_auth()
    if not ok:
        raise RuntimeError(msg)
    from google.auth.transport.requests import AuthorizedSession, Request  # type: ignore
    from google.oauth2.credentials import Credentials  # type: ignore

    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE))
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    return AuthorizedSession(creds)


def apply_video_stats(
    clips: list[dict[str, Any]],
    stats_by_id: dict[str, dict[str, int]],
    cfg: dict[str, Any],
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Update clip records with fetched stats and record viral/flop lessons once."""
    now = float(now_ts or datetime.now(timezone.utc).timestamp())
    yt_cfg = cfg.get("youtube", {})
    min_viral_views = int(yt_cfg.get("analytics_viral_min_views", 2000))
    max_flop_views = int(yt_cfg.get("analytics_flop_max_views", 150))

    updated_count = 0
    learned_viral = 0
    learned_flop = 0
    synced_at = datetime.now(timezone.utc).isoformat()

    for clip in clips:
        vid = str(clip.get("youtube_video_id") or "").strip()
        if not vid or vid not in stats_by_id:
            continue
        st = stats_by_id[vid]
        views = int(st.get("views", 0))
        likes = int(st.get("likes", 0))
        comments = int(st.get("comments", 0))

        patch: dict[str, Any] = {
            "yt_views": views,
            "yt_likes": likes,
            "yt_comments": comments,
            "yt_stats_synced_at": synced_at,
        }

        uploaded_ts = _parse_iso(str(clip.get("uploaded_at") or ""))
        age_hours = ((now - uploaded_ts) / 3600.0) if uploaded_ts else 0.0

        if not clip.get("analytics_learned"):
            if age_hours >= 24.0 and views >= min_viral_views:
                record_feedback(clip, "viral", f"Auto-synced: {views:,} views, {likes:,} likes")
                patch["analytics_learned"] = True
                learned_viral += 1
            elif age_hours >= 48.0 and views < max_flop_views:
                record_feedback(clip, "flop", f"Auto-synced: {views:,} views after 48h")
                patch["analytics_learned"] = True
                learned_flop += 1

        update_clip(str(clip["id"]), patch)
        updated_count += 1

    return {
        "ok": True,
        "updated": updated_count,
        "learned_viral": learned_viral,
        "learned_flop": learned_flop,
        "synced_at": synced_at,
    }


def sync_uploaded_clip_stats(cfg: dict[str, Any], session: Any = None) -> dict[str, Any]:
    """Fetch live statistics for all uploaded clips and update store + viral memory."""
    clips = [c for c in list_clips() if c.get("youtube_video_id")]
    if not clips:
        return {"ok": True, "updated": 0, "learned_viral": 0, "learned_flop": 0, "message": "No uploaded clips yet."}

    sess = session or _build_session()
    video_ids = list(dict.fromkeys(str(c["youtube_video_id"]).strip() for c in clips if c.get("youtube_video_id")))
    stats_by_id: dict[str, dict[str, int]] = {}

    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        resp = sess.get(
            "https://www.googleapis.com/youtube/v3/videos",
            params={"part": "statistics", "id": ",".join(batch)},
            timeout=30,
        )
        if resp.status_code in (401, 403):
            raise RuntimeError(
                "YouTube stats permission missing or expired. Re-run: start-clipper.bat youtube-auth"
            )
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("items", []):
            vid = str(item.get("id") or "")
            s = item.get("statistics") or {}
            if vid:
                stats_by_id[vid] = {
                    "views": int(s.get("viewCount", 0) or 0),
                    "likes": int(s.get("likeCount", 0) or 0),
                    "comments": int(s.get("commentCount", 0) or 0),
                }

    return apply_video_stats(clips, stats_by_id, cfg)
