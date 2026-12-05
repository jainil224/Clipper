"""Viral memory: store WHY a clip won and read it before cutting the next one.

Task 4: a single JSON memory file learns from every 8+/10 clip, every uploaded
clip, and every manual "went viral / flopped" feedback. The Gemini prompt and
the VOD moment ranking both read this file first, so the AI improves over time
instead of starting from zero on every stream.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import VIRAL_MEMORY_PATH, ensure_dirs

logger = logging.getLogger("clipper")
_LOCK = threading.Lock()
_MAX_CLIPS = 400
_MAX_LESSONS = 60
_MAX_PATTERN_KEYS = 40


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _empty_memory() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": _now(),
        "clips": [],
        "lessons": [],
        "patterns": {
            "hashtags": {},
            "tags": {},
            "categories": {},
            "title_styles": {},
            "keywords": {},
            "outcomes": {"viral": 0, "flop": 0},
        },
    }


def load_memory() -> dict[str, Any]:
    """Read the memory file, repairing missing keys without crashing."""
    ensure_dirs()
    mem = _empty_memory()
    if not VIRAL_MEMORY_PATH.exists():
        return mem
    try:
        raw = json.loads(VIRAL_MEMORY_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return mem
        mem.update({k: v for k, v in raw.items() if k in mem or k in ("lessons", "clips")})
        patterns = mem.get("patterns")
        if not isinstance(patterns, dict):
            patterns = _empty_memory()["patterns"]
        for key, default in _empty_memory()["patterns"].items():
            if key not in patterns or not isinstance(patterns[key], dict):
                patterns[key] = dict(default)
        mem["patterns"] = patterns
        if not isinstance(mem.get("clips"), list):
            mem["clips"] = []
        if not isinstance(mem.get("lessons"), list):
            mem["lessons"] = []
        return mem
    except Exception as exc:
        logger.warning("Viral memory file is unreadable (%s); starting a fresh one.", exc)
        return mem


def save_memory(mem: dict[str, Any]) -> None:
    """Persist memory atomically with caps so the file never grows forever."""
    ensure_dirs()
    clips = mem.get("clips") or []
    clips.sort(key=lambda c: str(c.get("learned_at", "")), reverse=True)
    mem["clips"] = clips[:_MAX_CLIPS]
    lessons = mem.get("lessons") or []
    mem["lessons"] = lessons[:_MAX_LESSONS]
    mem["updated_at"] = _now()

    patterns = mem.setdefault("patterns", {})
    for name in ("hashtags", "tags", "categories", "title_styles", "keywords"):
        mapping = patterns.get(name)
        if not isinstance(mapping, dict):
            patterns[name] = {}
            continue
        top = sorted(mapping.items(), key=lambda kv: float(kv[1] or 0), reverse=True)
        patterns[name] = {str(k): round(float(v), 2) for k, v in top[:_MAX_PATTERN_KEYS] if float(v or 0) > 0}

    tmp = VIRAL_MEMORY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(mem, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(VIRAL_MEMORY_PATH)


def _bump(mapping: dict[str, float], key: str, weight: float) -> None:
    key = str(key or "").strip()
    if not key or weight == 0:
        return
    mapping[key] = round(float(mapping.get(key, 0.0)) + float(weight), 2)


def _title_style(title: str) -> list[str]:
    """Extract reusable title patterns from a winning title."""
    t = str(title or "").strip()
    words = t.split()
    styles: list[str] = []
    if not t:
        return styles
    if "?" in t:
        styles.append("question hook")
    if "!" in t:
        styles.append("excited hook")
    if 3 <= len(words) <= 6:
        styles.append("short punch")
    elif len(words) >= 10:
        styles.append("long story")
    if re.search(r"\bgta\s*6\b", t, re.I):
        styles.append("game prefix")
    if re.search(r"\d", t):
        styles.append("number hook")
    if re.search(r"(bhai|yaar|bro|pagal|scene|kya)", t, re.I):
        styles.append("hinglish slang")
    if re.search(r"^(how|why|when|what|kaise|kyu)", t, re.I):
        styles.append("curiosity hook")
    if any(ord(ch) > 0x2100 for ch in t):
        styles.append("emoji hook")
    return styles


def _clip_signature(clip: dict[str, Any]) -> str:
    raw = f"{clip.get('title', '')}|{','.join(clip.get('hashtags', []) or [])}"
    return re.sub(r"\s+", " ", raw.lower()).strip()[:160]


def learn_clip(clip: dict[str, Any], outcome: str = "viral") -> dict[str, Any]:
    """Learn from a high-rated or uploaded clip and update pattern weights."""
    score = int(clip.get("score", 0) or 0)
    if outcome != "viral" and score < 8:
        return load_memory()
    weight = float(max(1, score - 6)) if outcome == "viral" else -2.0

    with _LOCK:
        mem = load_memory()
        sig = _clip_signature(clip)
        entry = {
            "id": str(clip.get("id", "")),
            "title": str(clip.get("title", "")),
            "hashtags": [str(h) for h in (clip.get("hashtags", []) or [])][:10],
            "tags": [str(t) for t in (clip.get("tags", []) or [])][:15],
            "category": str(clip.get("category", "other")),
            "category_label": str(clip.get("category_label", "")),
            "score": score,
            "mood": str(clip.get("mood", "")),
            "reason": str(clip.get("reason", "")),
            "outcome": outcome,
            "source": str(clip.get("trigger_source", "clip")),
            "learned_at": _now(),
        }
        mem["clips"] = [c for c in mem.get("clips", []) if _clip_signature(c) != sig]
        mem["clips"].insert(0, entry)

        if outcome == "viral":
            patterns = mem["patterns"]
            for h in entry["hashtags"]:
                _bump(patterns["hashtags"], h.lstrip("#").lower(), weight)
            for tag in entry["tags"]:
                _bump(patterns["tags"], tag.lower(), weight * 0.5)
            _bump(patterns["categories"], entry["category"], weight)
            for style in _title_style(entry["title"]):
                _bump(patterns["title_styles"], style, weight)
            for word in re.findall(r"[A-Za-z]{4,}", entry["title"].lower())[:8]:
                _bump(patterns["keywords"], word, weight * 0.3)
            patterns["outcomes"]["viral"] = int(patterns["outcomes"].get("viral", 0)) + 1

        if entry["reason"]:
            lesson = {
                "clip_id": entry["id"],
                "title": entry["title"],
                "score": score,
                "category": entry["category"],
                "lesson": entry["reason"],
                "outcome": outcome,
                "learned_at": entry["learned_at"],
            }
            mem["lessons"] = [l for l in mem.get("lessons", []) if l.get("lesson") != lesson["lesson"]]
            mem["lessons"].insert(0, lesson)
        save_memory(mem)
    logger.info("Viral memory learned clip %s (%s, %s/10).", entry["id"], outcome, score)
    return mem


def record_feedback(clip: dict[str, Any], outcome: str, note: str = "") -> dict[str, Any]:
    """User says a clip went viral or flopped; store the human reason."""
    outcome = "viral" if str(outcome).lower() in ("viral", "hit", "win") else "flop"
    with _LOCK:
        mem = load_memory()
        mem["patterns"].setdefault("outcomes", {"viral": 0, "flop": 0})
        mem["patterns"]["outcomes"][outcome] = int(mem["patterns"]["outcomes"].get(outcome, 0)) + 1
        lesson_text = str(note or "").strip() or (
            "Human marked this as viral." if outcome == "viral" else "Human marked this as a flop."
        )
        lesson = {
            "clip_id": str(clip.get("id", "")),
            "title": str(clip.get("title", "")),
            "score": int(clip.get("score", 0) or 0),
            "category": str(clip.get("category", "other")),
            "lesson": lesson_text,
            "outcome": outcome,
            "learned_at": _now(),
        }
        mem["lessons"] = [l for l in mem.get("lessons", []) if l.get("clip_id") != lesson["clip_id"] or l.get("lesson") != lesson["lesson"]]
        mem["lessons"].insert(0, lesson)
        for existing in mem.get("clips", []):
            if str(existing.get("id", "")) == lesson["clip_id"]:
                existing["outcome"] = outcome
                existing["feedback"] = lesson_text
                break
        else:
            if outcome == "viral":
                mem["clips"].insert(0, {
                    "id": lesson["clip_id"],
                    "title": lesson["title"],
                    "hashtags": list(clip.get("hashtags", []) or []),
                    "tags": list(clip.get("tags", []) or []),
                    "category": lesson["category"],
                    "score": lesson["score"],
                    "reason": lesson_text,
                    "outcome": outcome,
                    "learned_at": lesson["learned_at"],
                })
        save_memory(mem)
    return mem


def learn_trend_observation(trend: dict[str, Any]) -> None:
    """Store what is trending right now so offline runs still have guidance."""
    if not trend:
        return
    with _LOCK:
        mem = load_memory()
        patterns = mem["patterns"]
        for tag in trend.get("trending_hashtags", [])[:15]:
            _bump(patterns["hashtags"], str(tag).lstrip("#").lower(), 0.8)
        for keyword in trend.get("trending_keywords", [])[:20]:
            _bump(patterns["keywords"], str(keyword).lower(), 0.4)
        for video in trend.get("top_videos", [])[:10]:
            title = str(video.get("title", ""))
            for style in _title_style(title):
                _bump(patterns["title_styles"], style, 0.4)
        save_memory(mem)


def category_priors() -> dict[str, float]:
    """Normalised 0-1 memory weight per category for moment ranking."""
    mem = load_memory()
    cats = mem.get("patterns", {}).get("categories", {}) or {}
    if not cats:
        return {}
    top = max(float(v) for v in cats.values()) or 1.0
    return {str(k): round(float(v) / top, 2) for k, v in cats.items() if float(v) > 0}


def build_memory_context(max_chars: int = 1800) -> str:
    """Compact prompt block the AI must read before writing new metadata."""
    mem = load_memory()
    patterns = mem.get("patterns", {})
    clips = mem.get("clips", [])
    lessons = mem.get("lessons", [])
    if not clips and not lessons and not patterns.get("hashtags"):
        return ""

    lines: list[str] = ["PAST VIRAL MEMORY (learned from this channel, trust it over generic advice):"]
    outcomes = patterns.get("outcomes", {})
    lines.append(
        f"- Learned clips: {len(clips)} | user-marked viral: {outcomes.get('viral', 0)} | flops: {outcomes.get('flop', 0)}"
    )

    cats = sorted(patterns.get("categories", {}).items(), key=lambda kv: kv[1], reverse=True)[:5]
    if cats:
        lines.append("- Best clip types: " + ", ".join(f"{k} ({v:.1f})" for k, v in cats))
    hashtags = sorted(patterns.get("hashtags", {}).items(), key=lambda kv: kv[1], reverse=True)[:10]
    if hashtags:
        lines.append("- Winning hashtags: " + " ".join(f"#{k}" for k, _ in hashtags))
    styles = sorted(patterns.get("title_styles", {}).items(), key=lambda kv: kv[1], reverse=True)[:5]
    if styles:
        lines.append("- Winning title styles: " + ", ".join(f"{k} ({v:.1f})" for k, v in styles))

    recent_viral = [c for c in clips if c.get("outcome", "viral") == "viral"][:5]
    for c in recent_viral:
        reason = str(c.get("reason", "")).strip()
        if reason:
            lines.append(f"- {c.get('score', '?')}/10 [{c.get('category_label') or c.get('category')}] {c.get('title')}: {reason}")
    recent_flop = [l for l in lessons if l.get("outcome") == "flop"][:3]
    for l in recent_flop:
        lines.append(f"- AVOID: {l.get('title')}: {l.get('lesson')}")
    lines.append("RULE: copy the proven structure and energy, never copy a title word-for-word.")

    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 20].rsplit("\n", 1)[0] + "\n- (memory truncated)"
    return text


def memory_stats() -> dict[str, Any]:
    """Summary for the review UI."""
    mem = load_memory()
    patterns = mem.get("patterns", {})
    cats = sorted(patterns.get("categories", {}).items(), key=lambda kv: kv[1], reverse=True)[:6]
    hashtags = sorted(patterns.get("hashtags", {}).items(), key=lambda kv: kv[1], reverse=True)[:10]
    return {
        "updated_at": mem.get("updated_at", ""),
        "clips": len(mem.get("clips", [])),
        "outcomes": patterns.get("outcomes", {"viral": 0, "flop": 0}),
        "top_categories": [{"id": k, "weight": v} for k, v in cats],
        "top_hashtags": [f"#{k}" for k, _ in hashtags],
        "lessons": [
            {
                "title": l.get("title", ""),
                "lesson": l.get("lesson", ""),
                "outcome": l.get("outcome", ""),
                "score": l.get("score", 0),
                "category": l.get("category", ""),
            }
            for l in mem.get("lessons", [])[:10]
        ],
    }