"""Task 1: learn the SEO tags that high-view GTA videos actually use.

The clipper searches YouTube for the game, keeps the videos with the most
views, then reads their real metadata (tags array, description hashtags and
title keywords). Tags are weighted by views, filtered for relevance to this
game, cached for a day, and injected into the Gemini prompt so captions get
tags real winners use instead of invented ones.

Every failure degrades to the cached profile or a curated fallback, so a render
never dies because YouTube changed a page.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from .config import SEO_CACHE_PATH, ensure_dirs
from .trends import _run_ytdlp

logger = logging.getLogger("clipper")

MIN_VIEWS_DEFAULT = 50_000
DETAIL_VIDEOS_DEFAULT = 8
MAX_VIDEOS_DEFAULT = 15
TAG_LIMIT_DEFAULT = 15
CACHE_HOURS_DEFAULT = 24

# Words that carry no search value on their own.
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "you", "your", "from", "are",
    "was", "were", "his", "her", "its", "not", "but", "all", "can", "out", "new",
    "how", "why", "what", "when", "who", "day", "today", "video", "full", "part",
    "watch", "like", "subscribe", "comment", "share", "follow", "more", "best",
    "top", "vs", "in", "on", "of", "to", "a", "i", "is", "it", "my", "me", "we",
    "he", "she", "they", "at", "by", "or", "if", "so", "up", "no", "do", "get",
    "got", "will", "just", "now", "then", "than", "too", "very", "also", "about",
}

# Tags that exist to farm engagement, not to describe the clip.
_BLOCKED_TAGS = {
    "subscribe", "like", "share", "follow", "comment", "notification",
    "instagram", "telegram", "whatsapp", "discord", "giveaway", "free",
    "clickbait", "trending", "viral", "youtube", "youtuber", "sub4sub",
    "gta5", "gta v", "gta 5", "gta5 hindi", "gta 5 hindi", "gta v hindi",
    # Social links and livestream filler that leak in from descriptions.
    "facebook", "twitter", "tiktok", "twitch", "reddit", "channel", "live",
    "stream", "streaming", "streamer", "episode", "part", "series", "first",
    "second", "third", "our", "their", "official", "website", "link", "app",
}

# Other games pollute search results; keeping their tags would mislabel clips.
_FOREIGN_GAMES = re.compile(
    r"\b(minecraft|fortnite|free\s?fire|valorant|pubg|bgmi|call of duty|cod|"
    r"roblox|among\s?us|clash of clans|clash royale|fifa|fc 2[0-9]|efootball)\b",
    re.I,
)

# Safe generic tags that do not need to repeat across videos.
_GENERIC_OK = {
    "gameplay", "gaming", "shorts", "funny", "moments", "funny moments",
    "best moments", "epic moments", "walkthrough", "commentary", "gaming shorts",
    "gamer", "gta", "gta 6", "gta gameplay", "gta 6 gameplay",
}

CURATED_FALLBACK: dict[str, Any] = {
    "top_tags": [
        "gta 6", "gta 6 shorts", "gta 6 hindi", "gta 6 funny", "gta 6 gameplay",
        "gta 6 moments", "gta 6 update", "gta 6 hindi gameplay", "rockstar games",
        "gaming shorts", "funny gaming moments", "gta 6 reaction",
    ],
    "top_hashtags": [
        "#GTA6", "#GTA6Shorts", "#GTA6Hindi", "#Gaming", "#Shorts",
        "#GTA6Moments", "#GamerLife", "#HinglishGaming",
    ],
    "sources": [],
    "videos_analyzed": 0,
    "tags_found": 0,
    "fetched_at": "",
    "offline": True,
    "stale": False,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _weight(views: int) -> float:
    """A 10M-view video should outweigh a 60K-view one, but not by 160x."""
    return math.log10(max(0, int(views)) + 10.0)


def _normalize_tag(raw: str) -> str:
    tag = re.sub(r"\s+", " ", str(raw or "").replace("#", " ")).strip().lower()
    tag = re.sub(r"[^\w\s&'+-]", "", tag)
    return tag.strip(" -_")


def _tag_allowed(tag: str, game_name: str) -> bool:
    """Keep tags that describe this game or gaming in general."""
    if not tag or len(tag) < 3 or len(tag) > 40:
        return False
    if tag.isdigit():
        return False
    if tag in _BLOCKED_TAGS:
        return False
    if _FOREIGN_GAMES.search(tag):
        # "gta 6 vs minecraft" style tags are still about this game.
        return "gta" in tag
    return True


def _keywords_from_text(text: str, game_name: str) -> list[str]:
    """Unigrams + bigrams that look like real search phrases."""
    clean = str(text or "").lower()
    clean = re.sub(r"https?://\S+", " ", clean)
    clean = re.sub(r"#\w+", " ", clean)
    tokens = [t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9']{2,}", clean) if t not in _STOPWORDS]
    phrases: list[str] = list(tokens)
    for first, second in zip(tokens, tokens[1:]):
        phrases.append(f"{first} {second}")
    game_key = game_name.lower().split()[0] if game_name else "gta"
    return [p for p in phrases if _tag_allowed(p, game_name) and (game_key in p or len(p.split()) == 1)]


def _parse_hashtags(text: str) -> list[str]:
    return [f"#{m}" for m in re.findall(r"#([A-Za-z0-9_]{3,30})", str(text or ""))]


def _search_videos(queries: list[str], per_query: int) -> list[dict[str, Any]]:
    """Search results with view counts (fast flat extraction, no per-video call)."""
    found: list[dict[str, Any]] = []
    for query in queries[:4]:
        out = _run_ytdlp(
            ["--flat-playlist", "--dump-single-json", f"ytsearch{int(per_query)}:{query}"],
            timeout=30.0,
        )
        if not out:
            continue
        try:
            info = json.loads(out)
        except Exception:
            continue
        for entry in info.get("entries") or []:
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            vid = str(entry.get("id") or "")
            url = str(entry.get("url") or entry.get("webpage_url") or "")
            if vid and not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={vid}"
            if not url.startswith("http"):
                continue
            found.append(
                {
                    "id": vid,
                    "title": title,
                    "url": url,
                    "views": int(entry.get("view_count") or 0),
                    "duration": float(entry.get("duration") or 0),
                    "channel": str(entry.get("channel") or entry.get("uploader") or ""),
                }
            )

    unique: dict[str, dict[str, Any]] = {}
    for video in sorted(found, key=lambda v: v["views"], reverse=True):
        key = video["url"]
        if key not in unique:
            unique[key] = video
    return list(unique.values())


def _video_metadata(url: str) -> dict[str, Any] | None:
    """Full metadata for one video, including its real tag array when available."""
    out = _run_ytdlp(["--skip-download", "--no-playlist", "--dump-json", url], timeout=30.0)
    if not out:
        return None
    try:
        data = json.loads(out.strip().splitlines()[0])
    except Exception:
        return None
    description = str(data.get("description") or "")
    title = str(data.get("title") or "")
    return {
        "title": title,
        "url": url,
        "views": int(data.get("view_count") or 0),
        "tags": [str(t) for t in (data.get("tags") or []) if str(t).strip()],
        "hashtags": _parse_hashtags(title) + _parse_hashtags(description),
        "keywords": _keywords_from_text(f"{title} {description[:600]}", "gta 6"),
        "channel": str(data.get("uploader") or ""),
    }


def _build_profile(metas: list[dict[str, Any]], game_name: str, tag_limit: int) -> dict[str, Any]:
    """Weight every tag/hashtag/keyword by how many views the source video had."""
    tag_scores: defaultdict[str, float] = defaultdict(float)
    tag_docs: Counter[str] = Counter()
    hashtag_scores: defaultdict[str, float] = defaultdict(float)
    hashtag_docs: Counter[str] = Counter()
    sources: list[dict[str, Any]] = []
    total_views = 0

    for meta in metas:
        views = int(meta.get("views") or 0)
        weight = _weight(views)
        total_views += views
        sources.append(
            {
                "title": meta.get("title", "")[:110],
                "url": meta.get("url", ""),
                "views": views,
                "tags_used": len(meta.get("tags") or []),
            }
        )
        # Real creator tags are curated, so they count at full weight.
        for raw in meta.get("tags") or []:
            tag = _normalize_tag(raw)
            if not _tag_allowed(tag, game_name):
                continue
            tag_scores[tag] += weight
            tag_docs[tag] += 1
        # Title/description keywords are noisy: only multi-word phrases or
        # game-specific phrases survive, so social links never become tags.
        game_key = game_name.lower().split()[0] if game_name else "gta"
        for raw in meta.get("keywords") or []:
            tag = _normalize_tag(raw)
            if not _tag_allowed(tag, game_name):
                continue
            if len(tag.split()) < 2 and game_key and game_key not in tag:
                continue
            tag_scores[tag] += weight * 0.5
            tag_docs[tag] += 1
        for raw in meta.get("hashtags") or []:
            tag = _normalize_tag(raw)
            if not _tag_allowed(tag, game_name):
                continue
            hashtag_scores[tag] += weight
            hashtag_docs[tag] += 1

    game_key = game_name.lower().split()[0] if game_name else "gta"

    def _rank(
        scores: dict[str, float],
        limit: int,
        docs: Counter[str] | None = None,
    ) -> tuple[list[str], dict[str, int]]:
        """Repeated or game-specific tags only: one-off channel names are noise."""
        if not scores:
            return [], {}
        if docs is not None:
            scores = {
                name: score
                for name, score in scores.items()
                if name in _GENERIC_OK or game_key in name or docs.get(name, 0) >= 2
            }
            if not scores:
                return [], {}
        best = max(scores.values()) or 1.0
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        names = [name for name, _ in ordered]
        normalized = {name: int(round(score / best * 100)) for name, score in ordered}
        return names, normalized

    tag_limit_total = max(10, int(tag_limit) * 2)
    top_tags, tag_scores_norm = _rank(tag_scores, tag_limit_total, tag_docs)
    top_hashtags, hashtag_scores_norm = _rank(hashtag_scores, max(8, int(tag_limit)), hashtag_docs)

    return {
        "game": game_name,
        "fetched_at": _now(),
        "fetched_ts": datetime.now(timezone.utc).timestamp(),
        "videos_analyzed": len(metas),
        "total_views": total_views,
        "avg_views": int(total_views / len(metas)) if metas else 0,
        "tags_found": len(top_tags),
        "top_tags": top_tags,
        "tag_scores": tag_scores_norm,
        "top_hashtags": top_hashtags,
        "hashtag_scores": hashtag_scores_norm,
        "sources": sorted(sources, key=lambda s: s["views"], reverse=True)[:6],
        "offline": not metas,
        "stale": False,
    }


def get_seo_profile(game_name: str, cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Cached profile of the tags high-view videos are using right now."""
    ensure_dirs()
    seo_cfg = cfg.get("seo", {})
    if not bool(seo_cfg.get("enabled", True)):
        return dict(CURATED_FALLBACK, game=game_name)

    ttl_hours = float(seo_cfg.get("cache_hours", CACHE_HOURS_DEFAULT))
    max_videos = int(seo_cfg.get("max_videos", MAX_VIDEOS_DEFAULT))
    detail_videos = int(seo_cfg.get("detail_videos", DETAIL_VIDEOS_DEFAULT))
    min_views = int(seo_cfg.get("min_views", MIN_VIEWS_DEFAULT))
    tag_limit = int(seo_cfg.get("tag_limit", TAG_LIMIT_DEFAULT))
    queries = list(seo_cfg.get("search_queries") or [f"{game_name} shorts", f"{game_name} hindi"])

    cached: dict[str, Any] | None = None
    if SEO_CACHE_PATH.exists():
        try:
            cached = json.loads(SEO_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cached = None

    if cached and not force and cached.get("fetched_ts"):
        age_hours = (datetime.now(timezone.utc).timestamp() - float(cached["fetched_ts"])) / 3600.0
        if age_hours < ttl_hours:
            cached["stale"] = False
            cached["cache_age_hours"] = round(age_hours, 1)
            return cached

    try:
        videos = [v for v in _search_videos(queries, max_videos) if v["views"] >= min_views]
        metas: list[dict[str, Any]] = []
        for video in videos[: max(1, detail_videos)]:
            meta = _video_metadata(video["url"])
            if meta:
                if meta["views"] <= 0:
                    meta["views"] = video["views"]
                metas.append(meta)
        if not metas:
            raise RuntimeError("no video metadata returned")
        profile = _build_profile(metas, game_name, tag_limit)
        profile["cache_age_hours"] = 0
        profile["min_views"] = min_views
        SEO_CACHE_PATH.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(
            "SEO tag research updated: %d videos, %d tags, %d hashtags.",
            profile["videos_analyzed"], len(profile["top_tags"]), len(profile["top_hashtags"]),
        )
        return profile
    except Exception as exc:
        logger.warning("SEO tag research failed (%s); using cached/curated tags.", exc)
        if cached:
            cached["stale"] = True
            return cached
        fallback = dict(CURATED_FALLBACK)
        fallback.update({"game": game_name, "fetched_at": _now(), "fetched_ts": 0})
        return fallback


def context_for_prompt(profile: dict[str, Any], max_chars: int = 1100) -> str:
    """Prompt block: the exact tags real high-view videos are ranking with."""
    if not profile or not profile.get("top_tags"):
        return ""
    tags = ", ".join(profile["top_tags"][:14])
    hashtags = " ".join(profile.get("top_hashtags", [])[:8])
    lines = [
        "REAL SEO TAGS LEARNED FROM HIGH-VIEW VIDEOS (use these exact phrases in \"tags\"):",
        f"- Proven tags by views: {tags}",
        f"- Proven hashtags: {hashtags or 'none captured'}",
    ]
    sources = profile.get("sources") or []
    if sources:
        lines.append(
            "- Learned from: "
            + "; ".join(f"{s.get('title', '')} ({int(s.get('views', 0)):,} views)" for s in sources[:3])
        )
    lines.append("- Reuse these phrases where they honestly describe this clip. Never invent unrelated tags.")
    if profile.get("offline"):
        lines.append("- Offline fallback: these are evergreen tags for this game.")
    return "\n".join(lines)[:max_chars]


def merge_tags(existing: list[str], profile: dict[str, Any], limit: int = 15) -> list[str]:
    """Tip the tag list towards proven winners without losing clip-specific tags."""
    ordered: list[str] = []

    def add(raw: str) -> None:
        tag = str(raw or "").strip().lstrip("#").strip()
        if not tag or len(tag) > 40:
            return
        low = tag.lower()
        for existing in ordered:
            have = existing.lower()
            # "gta 6" adds nothing once "gta 6 funny" is already in the list.
            if have == low or low in have:
                return
        ordered.append(tag)

    current = [str(t).strip() for t in (existing or []) if str(t).strip()]
    for tag in current[:6]:
        add(tag)
    for tag in profile.get("top_tags", []):
        if len(ordered) >= max(6, limit - 4):
            break
        add(tag)
    for tag in current[6:]:
        if len(ordered) >= limit:
            break
        add(tag)
    return ordered[:limit]


def seo_summary(profile: dict[str, Any]) -> dict[str, Any]:
    """Small payload for the review UI."""
    return {
        "fetched_at": profile.get("fetched_at", ""),
        "stale": bool(profile.get("stale", False)),
        "offline": bool(profile.get("offline", False)),
        "videos_analyzed": int(profile.get("videos_analyzed", 0) or 0),
        "tags_found": int(profile.get("tags_found", 0) or 0),
        "top_tags": profile.get("top_tags", [])[:15],
        "tag_scores": profile.get("tag_scores", {}),
        "top_hashtags": profile.get("top_hashtags", [])[:10],
        "sources": [
            {"title": s.get("title", ""), "views": s.get("views", 0), "url": s.get("url", "")}
            for s in (profile.get("sources") or [])[:4]
        ],
    }