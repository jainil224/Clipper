"""Highlight intelligence: dynamic clip counts + AI-style segment categories.

Task 1: the number of clips is derived from the video length, never a fixed 20.
Task 8: every cut is classified (fight, card chori, mission complete, game over
reaction, funny, slow moment, hype, comment timestamp hotspot, ...) so the
metadata prompt, the UI filters, and the viral memory can all use it.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

# Category -> label/emoji/keyword weights. Hindi + Hinglish (Roman and Devanagari)
# + English are all covered because the creator speaks Hinglish.
CATEGORIES: dict[str, dict[str, Any]] = {
    "fight": {
        "label": "Fight / Action",
        "emoji": "[FIGHT]",
        "keywords": {
            "fight": 3, "fighting": 3, "lafda": 3, "maar diya": 4, "maar dala": 4,
            "maar": 2, "killed": 3, "kill": 2, "goli": 3, "shoot": 2,
            "shooting": 3, "1v1": 3, "clutch": 2, "police": 2, "wanted": 2,
            "chase": 2, "bhaag": 2, "bhag": 2, "action": 2, "destroyed": 2,
            "गोली": 3, "मार": 3, "लड़ाई": 4, "पुलिस": 2, "भाग": 2,
        },
    },
    "card_chori": {
        "label": "Card Chori / Heist",
        "emoji": "[CARD CHORI]",
        "keywords": {
            "card chori": 5, "card": 3, "chori": 4, "chori ho gayi": 5,
            "steal": 4, "stole": 4, "stealing": 4, "heist": 4, "robbery": 4,
            "rob": 3, "loot": 3, "loot liya": 4, "chor": 3, "bank": 2,
            "vault": 3, "safe": 2, "cash": 2, "paise": 2,
            "चोरी": 5, "कार्ड": 3, "लूट": 4, "पैसे": 2,
        },
    },
    "mission_complete": {
        "label": "Mission Complete",
        "emoji": "[MISSION]",
        "keywords": {
            "mission complete": 5, "mission passed": 5, "task complete": 5,
            "task done": 4, "complete": 3, "completed": 3, "passed": 3,
            "first try": 4, "ek hi try": 4, "jeet gaya": 4, "jeet liya": 3,
            "win": 2, "won": 2, "ho gaya": 2, "level up": 3, "unlocked": 3,
            "मिशन": 5, "पूरा": 3, "जीत": 4,
        },
    },
    "game_over_reaction": {
        "label": "Game Over Reaction",
        "emoji": "[GAME OVER]",
        "keywords": {
            "game over": 5, "mar gaya": 5, "mar gaye": 4, "died": 4, "death": 4,
            "respawn": 3, "wasted": 4, "fail": 3, "gir gaya": 3, "haar gaya": 4,
            "rip": 3, "frustration": 3, "मर गया": 5, "हार": 3, "मौत": 4,
        },
    },
    "funny": {
        "label": "Funny Moment",
        "emoji": "[FUNNY]",
        "keywords": {
            "funny": 4, "hassi": 4, "hasna": 3, "comedy": 4, "meme": 4,
            "lol": 3, "lmao": 3, "bhaisahab": 3, "kya kar raha": 3,
            "pagal": 3, "funn": 2, "हंसी": 4, "मजाक": 4, "पागल": 3,
        },
    },
    "slow_moment": {
        "label": "Slow / Chill Moment",
        "emoji": "[SLOW]",
        "keywords": {
            "slow": 4, "slowly": 4, "chill": 3, "aaram": 3, "calm": 3,
            "driving": 3, "drive": 2, "scenic": 4, "sunset": 3, "view": 2,
            "slow motion": 5, "slow-mo": 5, "धीरे": 4, "आराम": 3, "सुंदर": 3,
        },
    },
    "hype": {
        "label": "Hype Moment",
        "emoji": "[HYPE]",
        "keywords": {
            "hype": 4, "insane": 4, "crazy": 3, "op": 3, "goated": 4,
            "beast": 3, "clutch": 3, "wow": 2, "omg": 3, "no way": 3,
            "गजब": 4, "क्या बात": 3, "शानदार": 3,
        },
    },
    "comment_timestamp": {
        "label": "Comment Timestamp Hotspot",
        "emoji": "[COMMENT]",
        "keywords": {},
    },
    "other": {
        "label": "Other",
        "emoji": "[CLIP]",
        "keywords": {},
    },
}

# Stable order used by the UI filter bar and prompts.
CATEGORY_ORDER: list[str] = [
    "fight",
    "card_chori",
    "mission_complete",
    "game_over_reaction",
    "funny",
    "slow_moment",
    "hype",
    "comment_timestamp",
    "other",
]

TRIGGER_BOOSTS: dict[str, tuple[str, float]] = {
    "chat_spike": ("hype", 1.5),
    "chat_hype": ("hype", 2.0),
    "shout": ("hype", 1.0),
    "manual": ("hype", 0.5),
    "hotkey": ("hype", 0.5),
    "comment": ("comment_timestamp", 2.0),
    "heatmap": ("hype", 0.5),
}


def _clean(text: str) -> str:
    """Lowercase and collapse whitespace so keyword matching is predictable."""
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def list_categories() -> list[dict[str, str]]:
    """Return category metadata for the review UI and API."""
    return [
        {"id": key, "label": CATEGORIES[key]["label"], "emoji": CATEGORIES[key]["emoji"]}
        for key in CATEGORY_ORDER
    ]


def classify_text(
    text: str,
    trigger_types: Iterable[str] = (),
    comment_text: str = "",
) -> dict[str, Any]:
    """Score every category against transcript/comment text and pick the best.

    Returns category id, label, emoji, confidence (0-1), all matched categories,
    and the raw scores for debugging or memory weighting.
    """
    haystack = _clean(" ".join([str(text or ""), str(comment_text or "")]))
    scores: dict[str, float] = {key: 0.0 for key in CATEGORIES}

    for key, meta in CATEGORIES.items():
        for keyword, weight in meta.get("keywords", {}).items():
            if keyword and keyword in haystack:
                scores[key] += float(weight)

    triggers = [str(t).lower() for t in trigger_types]
    for trigger in triggers:
        boost = TRIGGER_BOOSTS.get(trigger)
        if boost:
            cat, weight = boost
            scores[cat] = scores.get(cat, 0.0) + weight

    best_key = max(scores, key=lambda k: scores[k])
    best_score = scores.get(best_key, 0.0)
    # A comment timestamp with no transcript signal is its own category.
    if best_score <= 0 and ("comment" in triggers or comment_text.strip()):
        best_key, best_score = "comment_timestamp", 2.0
    if best_score <= 0:
        best_key = "other"

    matched = [k for k in CATEGORY_ORDER if scores.get(k, 0.0) > 0]
    if best_key not in matched:
        matched.insert(0, best_key)
    confidence = 0.0 if best_key == "other" else min(1.0, best_score / 8.0)

    return {
        "category": best_key,
        "category_label": CATEGORIES[best_key]["label"],
        "category_emoji": CATEGORIES[best_key]["emoji"],
        "confidence": round(confidence, 2),
        "category_tags": matched[:4],
        "scores": {k: round(v, 1) for k, v in scores.items() if v > 0},
    }


def classify_clip(
    words: list[dict[str, Any]],
    trigger_types: Iterable[str] = (),
    comment_text: str = "",
) -> dict[str, Any]:
    """Classify a transcribed clip from Whisper words + trigger reasons."""
    transcript = " ".join(str(w.get("word", "")) for w in (words or []))
    return classify_text(transcript, trigger_types=trigger_types, comment_text=comment_text)


def plan_clip_count(duration_seconds: float, cfg: dict[str, Any]) -> int:
    """Task 1: derive candidate clip count from the real video length.

    Example: with minutes_per_clip = 4, a 2-hour stream yields 30 clips,
    a 20-minute video yields 5, and a 3-hour stream is capped by max_clips.
    """
    vod = cfg.get("vod", {})
    minutes_per_clip = max(0.5, float(vod.get("minutes_per_clip", 4.0)))
    min_clips = max(1, int(vod.get("min_clips", 4)))
    max_clips = max(min_clips, int(vod.get("max_clips", 60)))
    minutes = max(0.0, float(duration_seconds)) / 60.0
    if minutes <= 0:
        return min_clips
    planned = int(round(minutes / minutes_per_clip))
    return max(min_clips, min(max_clips, planned))


def plan_upload_count(ready_clips: int, cfg: dict[str, Any]) -> int:
    """Derive how many of the generated clips to upload from what is ready."""
    yt = cfg.get("youtube", {})
    total = max(0, int(ready_clips))
    if total <= 0:
        return 0
    ratio = float(yt.get("vod_top_upload_ratio", 0.35) or 0.0)
    if ratio > 0:
        planned = int(round(total * ratio))
    else:
        planned = int(yt.get("vod_top_upload", 10) or 10)
    low = max(1, int(yt.get("vod_top_upload_min", 3)))
    high = max(low, int(yt.get("vod_top_upload_max", 20)))
    return max(0, min(total, max(low, min(high, planned))))


def category_prior_bonus(category: str, priors: dict[str, float]) -> float:
    """Small ranking bonus from the viral memory (0 to +6)."""
    return min(6.0, max(0.0, float(priors.get(category, 0.0)) * 2.0))


def target_duration_bounds(category: str, mood: str, cfg: dict[str, Any]) -> tuple[float, float, str]:
    """Return (min_seconds, max_seconds, pacing_label) for this clip's category/mood."""
    cl_cfg = cfg.get("clip_lengths", {})
    short_cats = {str(c).lower() for c in cl_cfg.get("short_categories", ["funny", "fail", "rage", "glitch", "shock"])}
    cat = str(category or "").lower()
    md = str(mood or "").lower()
    if cat in short_cats or md in ("funny", "fail", "shock"):
        return (
            float(cl_cfg.get("short_min_seconds", 11.0)),
            float(cl_cfg.get("short_max_seconds", 19.0)),
            "Tight Loop",
        )
    return (
        float(cl_cfg.get("story_min_seconds", 26.0)),
        float(cl_cfg.get("story_max_seconds", 42.0)),
        "Story",
    )