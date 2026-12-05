"""Deterministic viral-pack builder for the review UI "Go Viral" action.

The normal pipeline only unlocks the description, hashtags, SEO tags and upload
tip when a clip scores at or above the configured threshold. This module builds a
complete, publish-ready pack for ANY clip on demand, so the creator can push a
lower-scored clip without waiting for Gemini (or while the Gemini quota is busy).

It is fully local and deterministic: it reuses the clip's existing title,
captions, hook and trend tags plus the cached SEO profile, so pressing the button
returns in milliseconds even when the internet or Gemini is unavailable.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .config import SEO_CACHE_PATH
from .highlights import CATEGORIES
from .titles import unique_title_for
from .upload_timing import best_time_for_clip, used_minutes

_FIRE = "\U0001F525"   # fire
_SKULL = "\U0001F480"  # skull
_LAUGH = "\U0001F602"  # laughing
_CHECK = "\u2705"      # check mark
_ROCKET = "\U0001F680" # rocket

# Per-category creative scaffolding. Hashtags are game-neutral here; the game
# hashtag is appended dynamically from config so "GTA 6" is never guessed wrong.
_CATEGORY_META: dict[str, dict[str, Any]] = {
    "fight": {
        "headline": "FULL FIGHT",
        "hashtags": ["#Fight", "#Clutch", "#Action", "#GamingClips", "#Shorts"],
        "tags": ["gta 6 fight", "gta 6 action", "clutch", "gta 6 gameplay", "gta 6 shorts"],
        "hook_line": "Bhai ne full fight kar di!",
        "tip": 'Pin a comment like "Kaun jeeta? Comment karo!" and put FIGHT on screen at 0s.',
    },
    "card_chori": {
        "headline": "CARD CHORI",
        "hashtags": ["#Heist", "#Robbery", "#Loot", "#GamingClips", "#Shorts"],
        "tags": ["gta 6 heist", "gta 6 robbery", "card chori", "gta 6 loot", "gta 6 shorts"],
        "hook_line": "Card chori ho gayi bhai!",
        "tip": 'On-screen text at 0s: "CARD CHORI HO GAYI". Ask "Kisne dekha ye?" in pinned comment.',
    },
    "mission_complete": {
        "headline": "MISSION PASSED",
        "hashtags": ["#MissionPassed", "#Win", "#GamingClips", "#Shorts"],
        "tags": ["gta 6 mission", "mission passed", "gta 6 win", "gta 6 gameplay", "gta 6 shorts"],
        "hook_line": "Mission ek hi try mein pass!",
        "tip": 'Put "FIRST TRY" on screen at 0s and pin "Kitne tries lage tumhe?" to spark comments.',
    },
    "game_over_reaction": {
        "headline": "GAME OVER",
        "hashtags": ["#GameOver", "#Fail", "#Rage", "#GamingClips", "#Shorts"],
        "tags": ["gta 6 fail", "game over", "gta 6 rage", "funny fail", "gta 6 shorts"],
        "hook_line": "Game over mein full rage!",
        "tip": 'Put "GAME OVER" on screen at 0s and pin "Ye pain sabko pata hai" to farm comments.',
    },
    "funny": {
        "headline": "YE KYA HUA",
        "hashtags": ["#Funny", "#Comedy", "#LOL", "#Memes", "#Shorts"],
        "tags": ["gta 6 funny", "gta 6 comedy", "funny gaming", "lol", "gta 6 shorts"],
        "hook_line": "Ye kya ho gaya bhai?",
        "tip": 'On-screen text at 0s: "YE KYA HUA". Pin "Tag that one friend" to boost shares.',
    },
    "slow_moment": {
        "headline": "SUNDAR VIEW",
        "hashtags": ["#Chill", "#Vibe", "#SlowMotion", "#GamingClips", "#Shorts"],
        "tags": ["gta 6 chill", "gta 6 scenic", "gta 6 vibe", "gaming chill", "gta 6 shorts"],
        "hook_line": "GTA 6 ka ye view dekho!",
        "tip": "Post at sunset hours and pin a song suggestion to lift watch time.",
    },
    "hype": {
        "headline": "INSANE MOMENT",
        "hashtags": ["#Hype", "#Insane", "#Clutch", "#GamingClips", "#Shorts"],
        "tags": ["gta 6 hype", "insane gameplay", "clutch", "gta 6 gameplay", "gta 6 shorts"],
        "hook_line": "Bhai ye moment insane tha!",
        "tip": 'Put "INSANE" on screen at 0s and pin "Next video mein kya karein?" for comments.',
    },
    "comment_timestamp": {
        "headline": "CHAT NE BOLA",
        "hashtags": ["#Reaction", "#Chat", "#Highlight", "#GamingClips", "#Shorts"],
        "tags": ["gta 6 reaction", "chat reaction", "gta 6 highlight", "gaming highlights", "gta 6 shorts"],
        "hook_line": "Chat ne bola tha, ab dekho!",
        "tip": "Show the chat message on screen for the first second and pin it in the comments.",
    },
    "other": {
        "headline": "BEST MOMENT",
        "hashtags": ["#Gaming", "#GamingClips", "#Highlight", "#Shorts"],
        "tags": ["gta 6", "gta 6 shorts", "gaming shorts", "gta 6 clip", "gta 6 hindi"],
        "hook_line": "Ye moment dekhna zaroori hai!",
        "tip": 'Put the strongest word on screen at 0s and pin "Ye dekha kya?" to start comments.',
    },
}


def _dedupe(values: list[str], limit: int) -> list[str]:
    """Case-insensitive dedupe that preserves order and caps the result."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = str(raw or "").strip()
        if not value:
            continue
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
        if len(out) >= limit:
            break
    return out


def _game_tag(game: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]", "", str(game or "Gaming"))
    return "#" + (clean or "Gaming")


def _cached_seo() -> dict[str, Any]:
    """Read the cached SEO profile directly so we never trigger a network call."""
    try:
        if SEO_CACHE_PATH.exists():
            data = json.loads(SEO_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        return {}
    return {}


def _caption_quote(clip: dict[str, Any], limit: int = 130) -> str:
    words: list[str] = []
    for word in clip.get("captions") or []:
        if not isinstance(word, dict):
            continue
        if str(word.get("speaker", "")).lower() == "game":
            continue
        text = str(word.get("word", "")).strip()
        if text:
            words.append(text)
    return " ".join(words)[:limit].strip()


def _other_clips(clip_id: Any) -> list[dict[str, Any]]:
    """Every other clip, read lazily so previews never pay for an extra copy."""
    try:
        from .store import list_clips

        return [c for c in list_clips() if str(c.get("id") or "") != str(clip_id or "")]
    except Exception:
        return []


def build_viral_pack(clip: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Build a complete viral pack for a clip, ignoring the 8/10 gate."""
    stream_cfg = cfg.get("stream", {}) or {}
    game = str(stream_cfg.get("game_name", "GTA 6") or "GTA 6")
    category = str(clip.get("category") or "other").lower()
    meta = _CATEGORY_META.get(category, _CATEGORY_META["other"])
    category_label = str(clip.get("category_label") or CATEGORIES.get(category, {}).get("label", "Other"))
    mood = str(clip.get("mood") or "hype")
    viral_min = max(1, min(10, int(cfg.get("virality", {}).get("viral_ready_min_score", 8))))

    cached = _cached_seo()
    cached_tags = [str(t) for t in cached.get("top_tags", []) if str(t).strip()][:10]
    cached_hashtags = [str(h) for h in cached.get("top_hashtags", []) if str(h).strip()][:4]
    trend_hashtags = [str(h) for h in (clip.get("trend_hashtags") or []) if str(h).startswith("#")]
    if not trend_hashtags:
        trend_hashtags = cached_hashtags

    # --- Hashtags -----------------------------------------------------------
    raw_hashtags = (
        [_game_tag(game)]
        + list(meta["hashtags"])
        + trend_hashtags[:2]
        + ["#Shorts"]
    )
    raw_hashtags = [
        h if str(h).startswith("#") else "#" + str(h).strip().replace(" ", "")
        for h in raw_hashtags
    ]
    hashtags = _dedupe(raw_hashtags, 8)

    # --- SEO tags -----------------------------------------------------------
    existing_tags = [str(t).strip() for t in (clip.get("tags") or []) if str(t).strip()]
    existing_seo = [str(t).strip() for t in (clip.get("seo_tags") or []) if str(t).strip()]
    tags = _dedupe(
        [game, f"{game} shorts", f"{game} hindi"]
        + list(meta["tags"])
        + existing_seo
        + existing_tags
        + cached_tags,
        15,
    )
    tags = [t.lstrip("#").strip() for t in tags if t.strip()][:15]

    # --- Title --------------------------------------------------------------
    # Reuse the existing title only when it is unique on the channel; otherwise
    # rewrite it from this clip's own strongest caption phrase so no two clips
    # end up with the same "GTA 6 - X & Y!" skeleton.
    others = [
        str(other.get("title") or "")
        for other in _other_clips(clip.get("id"))
        if str(other.get("title") or "").strip()
    ]
    title = unique_title_for(clip, others, cfg)
    if not title:
        title = f"{game} {meta['headline']} {_FIRE} #Shorts"
    if "#" not in title:
        title = f"{title} #Shorts"
    title = title[:100]

    # --- Description --------------------------------------------------------
    analysis = clip.get("analysis") if isinstance(clip.get("analysis"), dict) else {}
    what_happens = str(analysis.get("what_happens") or "").strip()
    quote = _caption_quote(clip)
    pieces = [str(meta["hook_line"])]
    if what_happens:
        pieces.append(what_happens)
    if quote:
        pieces.append(f'"{quote}"')
    pieces.append(f"Follow for daily {game} clips! {_ROCKET}")
    description = "\n\n".join(pieces)
    stream_url = str(stream_cfg.get("live_stream_url") or stream_cfg.get("youtube_channel_url") or "").strip()
    if stream_url:
        description += f"\n\nFull stream: {stream_url}"
    description = f"{description}\n\n{' '.join(hashtags)}".strip()[:4900]

    # --- Hook / tip / timing ------------------------------------------------
    hook_text = str(clip.get("hook_text") or "").strip() or str(meta["headline"]).title()
    upload_tip = str(clip.get("upload_tip") or "").strip() or str(meta["tip"])
    # Always resolve a per-clip slot: stored times that another clip already
    # owns are recomputed, so the channel never gets two identical recs.
    others_for_time = _other_clips(clip.get("id"))
    best_time = best_time_for_clip(clip, used_minutes(others_for_time))
    why_viral = str(clip.get("reason") or "").strip() or (
        f"Strong {category_label.lower()} beat with a clear hook and payoff - made for the Shorts scroll."
    )

    return {
        "title": title,
        "hook_text": hook_text,
        "description": description,
        "hashtags": hashtags,
        "tags": tags,
        "captions": list(clip.get("captions") or []),
        "upload_tip": upload_tip,
        "best_upload_time": best_time,
        "why_viral": why_viral,
        "category": category,
        "category_label": category_label,
        "mood": mood,
        "trend_hashtags": trend_hashtags[:10],
        "seo_tags_used": tags,
        "min_score": viral_min,
        "forced": True,
    }
