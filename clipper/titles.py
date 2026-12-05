"""Per-clip unique YouTube titles.

The AI writes a good title for each clip, but it reuses the same sentence
skeleton ("GTA 6 - X & Y!") across clips, so a channel ends up looking
repetitive. This module detects duplicate / near-duplicate titles and rewrites
ONLY those, using a clip-specific phrase taken from the captions plus a varied
template per category. Titles that are already distinct are never touched.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

# Words that carry no title value once the sentence is normalised.
_STOP = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "to", "of", "in", "on", "at", "for", "with", "this", "that", "it",
    "its", "you", "your", "i", "me", "my", "we", "our", "he", "she", "they",
    "them", "his", "her", "kya", "ye", "yeh", "hai", "ho", "gaya", "gayi",
    "ka", "ki", "ke", "ko", "se", "me", "mein", "par", "aur", "bhi", "ab",
    "toh", "na", "naa", "gta", "6", "shorts", "short", "video", "clip",
    "gaming", "watch", "till", "end",
}

# Words/beats that usually sit on the actual viral moment.
_HYPE = {
    "bhai", "dekh", "dekho", "clutch", "insane", "crazy", "pagal", "police",
    "gunfight", "shotgun", "fight", "chori", "loot", "cash", "paise",
    "mission", "fail", "crash", "bach", "bacha", "bachao", "wtf", "omg",
    "wow", "end", "last", "final", "goli", "maar", "bhag", "gir", "nikal",
    "help", "danger", "steal", "escape", "trap", "ambush", "rescue",
}

_TEMPLATES: dict[str, list[str]] = {
    "fight": [
        "{phrase} \U0001F631\U0001F525",
        "{game} Mein {phrase}! \U0001F525",
        "Ye Fight Dekh Lo: {phrase}",
        "{phrase} - Full Clutch! \U0001F624",
        "{game} Ka Crazy Moment: {phrase}",
    ],
    "card_chori": [
        "{phrase} \U0001F4B0",
        "Card Chori: {phrase}",
        "{phrase} - Full Heist \U0001F6A8",
        "{game} Mein {phrase} \U0001F631",
        "Ye Loot Dekh Lo: {phrase}",
    ],
    "mission_complete": [
        "{phrase} \u2705",
        "Mission Passed: {phrase}",
        "{phrase} - First Try! \U0001F525",
        "{game} Mission: {phrase}",
        "{phrase} \U0001F3AF",
    ],
    "game_over_reaction": [
        "{phrase} \U0001F480",
        "Game Over: {phrase}",
        "{phrase} - Full Rage \U0001F624",
        "{game} Fail: {phrase} \U0001F62D",
    ],
    "funny": [
        "{phrase} \U0001F602",
        "Ye Kya Hua: {phrase}",
        "{phrase}! \U0001F923",
        "Bhai Ye Dekho: {phrase}",
        "{game} Mein {phrase} \U0001F602",
    ],
    "slow_moment": [
        "{phrase} \u2728",
        "{game} Ka Best View: {phrase}",
        "{phrase} - Chill Vibes \U0001F305",
        "{phrase} \U0001F30A",
    ],
    "hype": [
        "{phrase} \U0001F92F",
        "{game} Ka {phrase}",
        "{phrase} - Insane Moment! \U0001F525",
        "Ye Dekhna Zaroori: {phrase}",
        "{phrase} \U0001F680",
    ],
    "comment_timestamp": [
        "{phrase} \U0001F602",
        "Chat Ne Bola: {phrase}",
        "{phrase} - Chat Reaction!",
        "{game} Chat Moment: {phrase}",
    ],
    "other": [
        "{phrase} \U0001F525",
        "{game}: {phrase}",
        "{phrase} - Watch Till End!",
        "{phrase} \U0001F631",
        "{game} Mein {phrase}",
        "{phrase} \U0001F680",
    ],
}

_FALLBACK_PHRASE = {
    "fight": "Epic Fight",
    "card_chori": "Card Chori",
    "mission_complete": "Mission Complete",
    "game_over_reaction": "Game Over",
    "funny": "Ye Kya Hua",
    "slow_moment": "Best Vice City View",
    "hype": "Insane Moment",
    "comment_timestamp": "Chat Reaction",
    "other": "Crazy Moment",
}

_TAILS = ["Full Clip", "Uncut Moment", "No Cuts", "Full Scene"]

# Words that appear in almost every AI title, so they add no uniqueness.
_GENERIC = {
    "crazy", "epic", "insane", "wild", "ultimate", "big", "new", "full",
    "moment", "moments", "action", "street", "vice", "city", "gameplay",
    "complete", "completed", "chaos", "grind", "scene", "viral", "shocking",
}


def _seed(clip: dict[str, Any]) -> int:
    raw = "|".join(
        str(clip.get(key) or "")
        for key in ("id", "category", "mood", "score", "trim_start", "trim_end", "created_at")
    )
    return int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10], 16)


def _norm_tokens(title: str) -> set[str]:
    text = re.sub(r"#\w+", " ", str(title or "").lower())
    text = re.sub(r"[^a-z0-9\u0900-\u097F\s]", " ", text)
    return {tok for tok in text.split() if len(tok) > 2 and tok not in _STOP}


def _collides(title: str, others: Iterable[str]) -> bool:
    """True when a title is identical or almost the same sentence as another."""
    clean = str(title or "").strip().lower()
    if not clean:
        return False
    mine = _norm_tokens(clean)
    if not mine:
        return False
    for other in others:
        theirs = str(other or "").strip().lower()
        if not theirs:
            continue
        if clean == theirs:
            return True
        tokens = _norm_tokens(theirs)
        if not tokens:
            continue
        overlap = len(mine & tokens) / max(1, len(mine | tokens))
        if overlap >= 0.62:
            return True
    return False


def _caption_words(clip: dict[str, Any]) -> list[str]:
    words: list[str] = []
    for item in clip.get("captions") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("speaker", "")).lower() == "game":
            continue
        word = re.sub(r"[^\w'!?]+", " ", str(item.get("word", ""))).strip()
        if word:
            words.append(word)
    return words


def _title_phrase(text: str) -> str:
    """Turn a raw caption excerpt into a clean 3-8 word title phrase."""
    text = re.sub(r"#\w+", " ", str(text or ""))
    text = re.sub(r"[^A-Za-z0-9\u0900-\u097F'!? ]+", " ", text)
    words = [w for w in text.split() if w]
    if not words:
        return ""
    words = words[:8]
    phrase = " ".join(words).strip(" ,.;:-")
    if not phrase:
        return ""
    return phrase[0].upper() + phrase[1:]


def _phrase_from_title(title: str) -> str:
    """Keep the distinctive nouns from an existing title, drop filler words."""
    text = re.sub(r"#\w+", " ", str(title or ""))
    text = re.sub(r"[^A-Za-z0-9\u0900-\u097F' ]+", " ", text)
    words = [
        word for word in text.split()
        if len(word) > 2 and word.lower() not in _STOP and word.lower() not in _GENERIC
    ]
    if len(words) < 2:
        return ""
    return " ".join(words[:7])


def _phrase(clip: dict[str, Any]) -> str:
    # The AI title already names the actual subject (Lucia, Donny, shotgun).
    # Reusing those nouns keeps the rewrite specific instead of random captions.
    from_title = _phrase_from_title(str(clip.get("title") or ""))
    if from_title:
        return from_title
    words = _caption_words(clip)
    best = ""
    best_score = -1.0
    for size in (4, 5, 6):
        if len(words) < size:
            continue
        for index in range(0, len(words) - size + 1):
            chunk = words[index:index + size]
            tokens = [t.lower().strip("!?.,") for t in chunk]
            score = (
                sum(2.5 for token in tokens if token in _HYPE)
                + sum(min(6, len(token)) for token in tokens) / 10.0
                + index * 0.04
            )
            if score > best_score:
                best_score = score
                best = " ".join(chunk)
    phrase = _title_phrase(best)
    if phrase:
        return phrase
    analysis = clip.get("analysis") if isinstance(clip.get("analysis"), dict) else {}
    what = str(analysis.get("what_happens") or "").strip()
    if what:
        return _title_phrase(what)
    return ""


def _render(template: str, phrase: str, game: str) -> str:
    # Never repeat the game twice when the caption already names it.
    game_clean = re.sub(r"\s+", " ", str(game or "")).strip()
    if game_clean:
        phrase = re.sub(re.escape(game_clean), " ", phrase, flags=re.IGNORECASE)
    phrase = re.sub(r"\s+", " ", phrase).strip(" ,.-")
    return template.format(phrase=phrase or "Crazy Moment", game=game_clean or "Game")


def _finish(title: str) -> str:
    title = re.sub(r"\s+", " ", str(title or "")).strip()
    title = re.sub(r"\s+#", " #", title)
    if len(title) > 96:
        title = title[:95].rstrip(" ,-&") + "\u2026"
    return title


def unique_title_for(
    clip: dict[str, Any],
    others: Iterable[str],
    cfg: dict[str, Any] | None = None,
) -> str:
    """Return the clip's title, rewritten only if it clashes with another clip."""
    others = [str(t) for t in others if str(t or "").strip()]
    title = str(clip.get("title") or "").strip()
    if title and not _collides(title, others):
        return title

    stream_cfg = (cfg or {}).get("stream", {}) or {}
    game = str(stream_cfg.get("game_name", "GTA 6") or "GTA 6")
    category = str(clip.get("category") or "other").lower()
    templates = _TEMPLATES.get(category, _TEMPLATES["other"])
    phrase = _phrase(clip) or _FALLBACK_PHRASE.get(category, "Crazy Moment")
    seed = _seed(clip)

    for attempt in range(len(templates) * 3):
        template = templates[(seed + attempt) % len(templates)]
        candidate = _finish(_render(template, phrase, game))
        if candidate and not _collides(candidate, others):
            return candidate

    for index, tail in enumerate(_TAILS):
        candidate = _finish(f"{_render(templates[(seed + index) % len(templates)], phrase, game)} - {tail}")
        if candidate and not _collides(candidate, others):
            return candidate

    return _finish(f"{phrase} - {game} Short #{seed % 97 + 1}")


def normalize_existing_titles(cfg: dict[str, Any], include_uploaded: bool = False) -> list[dict[str, str]]:
    """Rewrite only clashing titles on existing clips; return what changed."""
    from .store import list_clips, update_clip

    clips = sorted(list_clips(), key=lambda c: str(c.get("created_at") or ""))
    kept: list[str] = []
    changed: list[dict[str, str]] = []
    for clip in clips:
        old = str(clip.get("title") or "").strip()
        uploaded = bool(clip.get("youtube_video_id") or clip.get("youtube_status") == "uploaded")
        if uploaded and not include_uploaded:
            kept.append(old)
            continue
        new = unique_title_for(clip, kept, cfg)
        if new and new != old:
            patch: dict[str, Any] = {"title": new}
            if old:
                patch["title_before_dedupe"] = old
            update_clip(str(clip.get("id") or ""), patch)
            changed.append({"id": str(clip.get("id") or ""), "before": old, "after": new})
        kept.append(new or old)
    return changed