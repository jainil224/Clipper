"""Post phase: YouTube Data API v3 upload (privacy from config) with 6 Mbps cap and 70/day limit."""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DATA_DIR, ROOT_DIR
from .store import count_recent_uploads

logger = logging.getLogger("clipper")

CLIENT_SECRETS_FILE = ROOT_DIR / "youtube_client.json"
TOKEN_FILE = DATA_DIR / "youtube_token.json"
UPLOAD_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]
_UPLOAD_LOCK = threading.Lock()
_THUMB_MAX_BYTES = 2_000_000


@dataclass
class UploadOutcome:
    """Result of one upload, including whether the cover thumbnail was applied."""

    video_id: str
    thumbnail_status: str = "skipped"


_HASHTAG_RE = re.compile(r"(?<!\w)#([0-9A-Za-z_]+)")


def _hashtag_token(value: Any) -> str:
    """Normalise any label into a valid YouTube hashtag, or '' when unusable."""
    token = re.sub(r"[^0-9A-Za-z_]", "", str(value or ""))
    return f"#{token}" if token else ""


def build_hashtag_block(
    hashtags: list[str] | None,
    tags: list[str] | None,
    title: str,
    description: str,
    game: str,
) -> list[str]:
    """Return 3-8 unique hashtags, never just the lone #Shorts fallback.

    YouTube renders the first three description hashtags above the title, so a
    clean, deduped block at the very top of the description is what makes every
    tag visible after upload (the old code could append only '#Shorts' when a
    clip had no hashtags stored).
    """
    found = _HASHTAG_RE.findall(f"{title or ''}\n{description or ''}")
    candidates: list[str] = []
    candidates.extend(_hashtag_token(tag) for tag in (hashtags or []))
    candidates.extend(_hashtag_token(tag) for tag in found)
    candidates.append(_hashtag_token(game))
    candidates.append(_hashtag_token(f"{game}Shorts"))
    candidates.extend(_hashtag_token(tag) for tag in (tags or [])[:5])
    candidates.append("#Shorts")

    out: list[str] = []
    seen: set[str] = set()
    for token in candidates:
        if not token:
            continue
        key = token.lower()
        # #Shorts is reserved for a guaranteed slot so a long tag list can never
        # push it out of the block.
        if key in seen or key == "#shorts":
            continue
        seen.add(key)
        out.append(token)
        if len(out) >= 7:
            break
    out.insert(min(2, len(out)), "#Shorts")
    return out[:8]


def compose_description(
    description: str, hashtags: list[str] | str, stream_url: str = ""
) -> str:
    """Put a single clean hashtag block first, then body text, then stream link."""
    if isinstance(hashtags, str):
        hashtags = hashtags.split()
    block = [str(tag).strip() for tag in (hashtags or []) if str(tag).strip()]
    body = _HASHTAG_RE.sub("", str(description or ""))
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    parts = [" ".join(block)]
    if body:
        parts.append(body)
    if stream_url:
        parts.append(f"Full stream: {stream_url}")
    return "\n\n".join(part for part in parts if part).strip()[:4900]


def _thumbnail_error(resp: Any) -> str:
    """Turn a YouTube error response into one readable line for the Review UI."""
    message = ""
    reason = ""
    try:
        payload = resp.json()
    except Exception:
        payload = {}
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            message = str(err.get("message") or "")
            for detail in err.get("errors") or []:
                if isinstance(detail, dict) and detail.get("reason"):
                    reason = str(detail["reason"])
                    break
    if reason and message:
        message = f"{message} ({reason})"
    elif reason:
        message = reason
    if not message:
        message = str(getattr(resp, "text", "") or "")[:200]
    status = getattr(resp, "status_code", 0)
    if "not verified" in message.lower() or "verify" in message.lower():
        message += " - verify your YouTube channel by phone to use custom thumbnails."
    return f"YouTube rejected the cover (HTTP {status}): {message}".strip()


def set_video_thumbnail(video_id: str, image_path: Path, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Set a custom thumbnail on an already-uploaded video, with retries and a real error."""
    vid = str(video_id or "").strip()
    if not vid:
        return {"ok": False, "error": "No YouTube video id on this clip."}
    src = Path(str(image_path or ""))
    if not src.exists():
        return {"ok": False, "error": "The selected cover image file is missing."}
    ok, msg = check_youtube_auth()
    if not ok:
        return {"ok": False, "error": msg}

    from .covers import prepare_thumbnail

    try:
        prepared = prepare_thumbnail(src)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

    from google.auth.transport.requests import AuthorizedSession, Request  # type: ignore
    from google.oauth2.credentials import Credentials  # type: ignore

    try:
        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), UPLOAD_SCOPES)
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    except Exception as exc:
        return {"ok": False, "error": f"YouTube auth error: {exc}"}

    session = AuthorizedSession(creds)
    last_error = ""
    for attempt in range(3):
        try:
            resp = session.post(
                f"https://www.googleapis.com/upload/youtube/v3/thumbnails/set?videoId={vid}&uploadType=media",
                data=prepared.read_bytes(),
                headers={"Content-Type": "image/jpeg"},
                timeout=45,
            )
        except Exception as exc:
            last_error = str(exc)
        else:
            if resp.status_code in (200, 201):
                logger.info("Thumbnail applied to https://youtu.be/%s", vid)
                return {"ok": True, "error": ""}
            last_error = _thumbnail_error(resp)
        if attempt < 2:
            time.sleep(2.0 + attempt * 3.0)
    logger.warning("Thumbnail upload failed for %s: %s", vid, last_error)
    return {"ok": False, "error": last_error}


def check_youtube_auth() -> tuple[bool, str]:
    """Check whether youtube_client.json and valid OAuth credentials exist."""
    if not CLIENT_SECRETS_FILE.exists():
        return False, "Missing youtube_client.json in D:\\auto clips"
    if not TOKEN_FILE.exists():
        return False, "Not logged in yet. Run: start-clipper.bat youtube-auth"
    try:
        from google.auth.transport.requests import Request  # type: ignore
        from google.oauth2.credentials import Credentials  # type: ignore

        creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), UPLOAD_SCOPES)
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
        if creds.valid:
            return True, "YouTube OAuth token is valid"
        return False, "YouTube token is invalid. Run: start-clipper.bat youtube-auth"
    except Exception as exc:
        msg = str(exc)
        if "invalid_grant" in msg.lower():
            return (
                False,
                "YouTube login expired (7-day Testing limit: invalid_grant). Run: start-clipper.bat youtube-auth",
            )
        return False, f"YouTube auth error: {msg}"


def run_youtube_login() -> None:
    """Open browser OAuth flow and save token locally to data/youtube_token.json."""
    if not CLIENT_SECRETS_FILE.exists():
        raise FileNotFoundError(
            f"Put your Google Cloud OAuth Desktop JSON at {CLIENT_SECRETS_FILE} first."
        )
    from google_auth_oauthlib.flow import InstalledAppFlow  # type: ignore

    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRETS_FILE), SCOPES)
    creds = flow.run_local_server(port=0)
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")
    print("YouTube login succeeded! Token saved to", TOKEN_FILE)


def upload_private_short(
    video_path: Path,
    title: str,
    hashtags: list[str],
    cfg: dict[str, Any],
    description_extra: str = "",
    tags: list[str] | None = None,
    source_url: str = "",
    on_progress: Callable[[int, int], None] | None = None,
    thumbnail_path: Path | None = None,
) -> UploadOutcome:
    """Upload one Short at a time as PRIVATE, throttled to upload_cap_mbps, max 70/day."""
    yt_cfg = cfg.get("youtube", {})
    max_daily = int(yt_cfg.get("max_daily_uploads", 70))
    if count_recent_uploads(24) >= max_daily:
        raise RuntimeError(f"Daily auto-upload limit ({max_daily}/24h) reached.")

    ok, msg = check_youtube_auth()
    if not ok:
        raise RuntimeError(msg)

    from google.auth.transport.requests import AuthorizedSession, Request  # type: ignore
    from google.oauth2.credentials import Credentials  # type: ignore

    creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), UPLOAD_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    session = AuthorizedSession(creds)

    stream_url = source_url or cfg.get("stream", {}).get("live_stream_url") or cfg.get("stream", {}).get("youtube_channel_url") or ""
    game = str(cfg.get("stream", {}).get("game_name", "Gaming") or "Gaming")
    hashtag_block = build_hashtag_block(hashtags, tags, title, description_extra, game)
    description = compose_description(description_extra, hashtag_block, stream_url)

    clean_tags = [t.lstrip("#").strip() for t in (tags or hashtags) if t.strip()][:15]
    snippet: dict[str, Any] = {
        "title": title[:100],
        "description": description[:4900],
        "categoryId": "20",  # Gaming
    }
    if clean_tags:
        snippet["tags"] = clean_tags

    # PRIVATE-ONLY POLICY: every upload is forced to private, no matter what
    # config.toml says. A clip can never be published or unlisted from here.
    configured_privacy = str(yt_cfg.get("privacy_status", "private") or "private").strip().lower()
    privacy = "private"
    if configured_privacy != "private":
        logger.warning(
            "privacy_status=%s is ignored: uploads are private-only by policy.",
            configured_privacy,
        )
    body = {
        "snippet": snippet,
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    cap_mbps = float(yt_cfg.get("upload_cap_mbps", 6.0))
    bytes_per_sec = max(125_000.0, (cap_mbps * 1_000_000.0) / 8.0)
    chunk_size = 1024 * 1024  # 1 MB chunks (multiple of 256 KB as required by YouTube resumable API)
    total_bytes = video_path.stat().st_size

    def _report(sent_bytes: int) -> None:
        if on_progress is None:
            return
        try:
            on_progress(int(sent_bytes), int(total_bytes))
        except Exception:
            logger.debug("Upload progress callback failed", exc_info=True)

    def _start_upload(privacy_value: str):
        body["status"]["privacyStatus"] = privacy_value
        resp = session.post(
            "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status",
            json=body,
            headers={
                "X-Upload-Content-Length": str(total_bytes),
                "X-Upload-Content-Type": "video/mp4",
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.headers["Location"]

    with _UPLOAD_LOCK:
        try:
            upload_url = _start_upload(privacy)
        except Exception as exc:
            if privacy == "private":
                raise
            # Some Google Cloud projects are not verified for public uploads yet
            # and reject the request. Never fail the upload; fall back to private
            # and log so the creator knows why it is not public.
            logger.warning(
                "Upload as %s was rejected (%s). Retrying as private - verify your "
                "Google Cloud project for public YouTube uploads to make them public.",
                privacy,
                exc,
            )
            upload_url = _start_upload("private")
        _report(0)

        vid_id = ""
        with video_path.open("rb") as f:
            offset = 0
            while offset < total_bytes:
                t0 = time.monotonic()
                chunk = f.read(chunk_size)
                end = offset + len(chunk) - 1
                put_resp = session.put(
                    upload_url,
                    data=chunk,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{total_bytes}",
                    },
                    timeout=60,
                )
                if put_resp.status_code in (200, 201):
                    vid_id = put_resp.json().get("id", "")
                    _report(total_bytes)
                    break
                if put_resp.status_code != 308:
                    put_resp.raise_for_status()
                offset += len(chunk)
                _report(min(offset, total_bytes))
                elapsed = time.monotonic() - t0
                target_time = len(chunk) / bytes_per_sec
                if elapsed < target_time:
                    time.sleep(target_time - elapsed)

        thumbnail_status = "skipped"
        if vid_id and thumbnail_path and thumbnail_path.exists():
            thumb = set_video_thumbnail(vid_id, thumbnail_path, cfg)
            thumbnail_status = "ok" if thumb["ok"] else f"error: {thumb['error']}"

        logger.info("Uploaded PRIVATE Short to YouTube: https://youtu.be/%s", vid_id)
        return UploadOutcome(video_id=vid_id, thumbnail_status=thumbnail_status)
