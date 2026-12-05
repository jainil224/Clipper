"""Per-clip viral upload timing (IST).

Every clip gets its own posting slot. The slot is driven by clip-specific
signals (category, mood, score, duration and clip id) so two clips never
recommend the exact same minute, and the reason line explains the window.
The result is deterministic: rebuilding a pack never changes a clip's time.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

# window key -> (start minute of day, end minute of day, human reason)
_WINDOWS: dict[str, tuple[int, int, str]] = {
    "morning": (8 * 60 + 15, 10 * 60 + 15, "morning commute scroll"),
    "lunch": (12 * 60 + 30, 14 * 60 + 30, "lunch-break discovery peak"),
    "evening": (17 * 60 + 30, 19 * 60 + 30, "evening gaming Shorts surge"),
    "prime": (19 * 60 + 30, 21 * 60 + 30, "prime-night entertainment scroll"),
    "late": (21 * 60 + 30, 23 * 60 + 30, "late-night binge window"),
}

_CATEGORY_PREF: dict[str, list[str]] = {
    "fight": ["prime", "evening", "late"],
    "card_chori": ["evening", "prime", "late"],
    "mission_complete": ["evening", "lunch", "prime"],
    "game_over_reaction": ["late", "prime", "evening"],
    "funny": ["prime", "late", "evening"],
    "slow_moment": ["evening", "morning", "lunch"],
    "hype": ["prime", "evening", "late"],
    "comment_timestamp": ["late", "prime", "evening"],
    "other": ["evening", "prime", "lunch", "late"],
}

_MOOD_PREF: dict[str, list[str]] = {
    "shock": ["lunch", "prime", "late"],
    "funny": ["prime", "late"],
    "fail": ["late", "prime"],
    "hype": ["prime", "evening"],
    "wholesome": ["morning", "evening"],
    "chill": ["evening", "morning"],
}

_SLOT_MINUTES = 25


def _seed(clip: dict[str, Any]) -> int:
    raw = "|".join(
        str(clip.get(key) or "")
        for key in ("id", "category", "mood", "score", "trim_start", "trim_end", "created_at")
    )
    return int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12], 16)


def _fmt(minutes: int) -> str:
    minutes = int(minutes) % (24 * 60)
    hour = minutes // 60
    minute = minutes % 60
    suffix = "AM" if hour < 12 else "PM"
    hour12 = hour % 12 or 12
    return f"{hour12}:{minute:02d} {suffix}"


def start_minutes(text: str) -> int | None:
    """Extract the first clock time in a label, in minutes since midnight IST."""
    match = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(AM|PM)", str(text or ""), re.IGNORECASE)
    if not match:
        return None
    hour = int(match.group(1)) % 12
    minute = int(match.group(2) or 0)
    if match.group(3).upper() == "PM":
        hour += 12
    return hour * 60 + minute


def used_minutes(clips: Iterable[dict[str, Any]]) -> set[int]:
    used: set[int] = set()
    for clip in clips:
        value = start_minutes(str(clip.get("best_upload_time") or ""))
        if value is not None:
            used.add(value)
    return used


def _preferences(category: str, mood: str) -> list[str]:
    prefs: list[str] = []
    for key in _MOOD_PREF.get(mood, [])[:2] + _CATEGORY_PREF.get(category, _CATEGORY_PREF["other"]):
        if key not in prefs:
            prefs.append(key)
    return prefs or _CATEGORY_PREF["other"]


def best_time_for_clip(
    clip: dict[str, Any],
    used: set[int] | None = None,
    prefer_stored: bool = True,
) -> str:
    """Return a unique IST slot label for this clip."""
    used = used if used is not None else set()
    category = str(clip.get("category") or "other").lower()
    mood = str(clip.get("mood") or "").lower()

    stored = str(clip.get("best_upload_time") or "").strip()
    if prefer_stored and stored:
        stored_minutes = start_minutes(stored)
        # Keep a hand-edited / AI-picked time, but only if no other clip uses it.
        if stored_minutes is not None and stored_minutes not in used:
            used.add(stored_minutes)
            return stored

    seed = _seed(clip)
    prefs = _preferences(category, mood)
    duration = 0.0
    try:
        duration = float(clip.get("trim_end") or 0) - float(clip.get("trim_start") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    # Short, punchy clips do better in the quick-scroll windows.
    if 0 < duration <= 25 and "late" in prefs:
        prefs = ["late"] + [p for p in prefs if p != "late"]

    for attempt in range(len(prefs) * 40):
        window_key = prefs[(seed + attempt // 8) % len(prefs)]
        start, end, reason = _WINDOWS[window_key]
        span = max(_SLOT_MINUTES + 5, end - start)
        offset = (seed // (attempt + 1) + attempt * 7) % (span - _SLOT_MINUTES)
        minute = start + offset
        if minute in used:
            continue
        used.add(minute)
        label = f"{_fmt(minute)} \u2013 {_fmt(minute + _SLOT_MINUTES)} IST ({reason})"
        return label

    minute = _WINDOWS[prefs[0]][0] + (seed % 50)
    used.add(minute)
    return f"{_fmt(minute)} \u2013 {_fmt(minute + _SLOT_MINUTES)} IST (best available slot)"


def assign_missing_times(clips: list[dict[str, Any]], force: bool = False) -> list[dict[str, str]]:
    """Give every clip a unique time, returning the ones that changed."""
    from .store import update_clip

    used = used_minutes([] if force else clips)
    changed: list[dict[str, str]] = []
    for clip in sorted(clips, key=lambda c: str(c.get("created_at") or "")):
        clip_id = str(clip.get("id") or "")
        if not clip_id:
            continue
        before = str(clip.get("best_upload_time") or "")
        after = best_time_for_clip(clip, used, prefer_stored=not force)
        if after != before:
            update_clip(clip_id, {"best_upload_time": after})
            changed.append({"id": clip_id, "before": before, "after": after})
    return changed