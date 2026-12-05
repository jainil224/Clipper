"""Live trend research (Task 2 + Task 6).

Before the AI writes a title, description, tags or hashtags it checks what is
actually trending right now for the game: Google Trends RSS + the current top
YouTube Shorts for GTA 6 style search queries. Everything is cached so a long
VOD run does not hammer the network, and every failure degrades to cached or
curated data instead of crashing a render.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from .config import TRENDS_CACHE_PATH, ensure_dirs

logger = logging.getLogger("clipper")
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) GTA6Clipper/1.0"
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "you", "your", "from", "are",
    "was", "were", "his", "her", "its", "not", "but", "all", "can", "out", "new",
    "how", "why", "what", "when", "who", "day", "today", "gta", "6", "shorts", "short",
    "video", "youtube", "full", "best", "top", "vs", "in", "on", "of", "to", "a", "i",
}

CURATED_FALLBACK: dict[str, Any] = {
    "trending_hashtags": [
        "#GTA6", "#GTA6Shorts", "#GTA6Hindi", "#Gaming", "#Shorts",
        "#GTA6Moments", "#GamerLife", "#FunnyShorts", "#HinglishGaming", "#ViralShorts",
    ],
    "trending_keywords": [
        "gta 6", "gta 6 hindi", "gta 6 funny", "gta 6 shorts", "mission", "heist",
        "police chase", "reaction", "card chori", "game over",
    ],
    "google_trends": [],
    "top_videos": [],
    "title_stats": {},
    "fetched_at": "",
    "offline": True,
    "stale": False,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _http_get(url: str, timeout: float = 12.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/rss+xml,text/xml,*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed trusted URLs
        return resp.read().decode("utf-8", errors="replace")


def _google_trends(geo: str) -> list[str]:
    """Daily trending searches relevant to gaming from Google Trends RSS."""
    try:
        xml = _http_get(f"https://trends.google.com/trending/rss?geo={geo}")
        root = ElementTree.fromstring(xml)
        titles: list[str] = []
        for item in root.iter("item"):
            title = (item.findtext("title") or "").strip()
            if title:
                titles.append(title)
        gaming = [t for t in titles if re.search(r"(gta|game|gaming|playstation|xbox|rockstar|stream|esports)", t, re.I)]
        # Generic daily news noise is worse than no signal, so return nothing instead.
        return gaming[:12]
    except Exception as exc:
        logger.info("Google Trends check skipped (%s).", exc)
        return []


def _run_ytdlp(args: list[str], timeout: float = 30.0) -> str:
    """Run yt-dlp, retrying without the JS runtime flag on older builds."""
    base = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--ignore-errors"]
    attempts = [base + ["--js-runtimes", "node"] + args, base + args]
    last_error = ""
    for cmd in attempts:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            if res.returncode == 0 and res.stdout.strip():
                return res.stdout
            last_error = (res.stderr or "")[-200:]
        except Exception as exc:
            last_error = str(exc)
    logger.info("YouTube trend search skipped (%s).", last_error)
    return ""


def _youtube_shorts(queries: list[str], limit: int) -> list[dict[str, Any]]:
    """Fetch metadata for the current top Shorts matching the game queries."""
    videos: list[dict[str, Any]] = []
    for query in queries[:3]:
        out = _run_ytdlp(
            ["--flat-playlist", "--dump-single-json", f"ytsearch{int(limit)}:{query}"],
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
            url = str(entry.get("url") or entry.get("webpage_url") or "")
            vid = str(entry.get("id") or "")
            if vid and not url.startswith("http"):
                url = f"https://www.youtube.com/watch?v={vid}"
            videos.append(
                {
                    "title": title,
                    "url": url,
                    "views": int(entry.get("view_count") or 0),
                    "duration": float(entry.get("duration") or 0),
                    "channel": str(entry.get("channel") or entry.get("uploader") or ""),
                    "query": query,
                }
            )
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for video in sorted(videos, key=lambda v: v["views"], reverse=True):
        key = video["title"].lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(video)
    return unique[: max(5, int(limit))]


def _analyze_videos(videos: list[dict[str, Any]]) -> tuple[list[str], list[str], dict[str, Any]]:
    """Task 2: extract the pattern (hashtags, keywords, title style, viral takeaways) from winners."""
    hashtag_counts: Counter[str] = Counter()
    keyword_counts: Counter[str] = Counter()
    title_lengths: list[int] = []
    emoji_titles = 0
    question_titles = 0
    caps_titles = 0
    hooks: list[str] = []

    for video in videos:
        title = str(video.get("title") or "")
        title_lengths.append(len(title.split()))
        for tag in re.findall(r"#([A-Za-z0-9_]{3,})", title):
            if tag.isdigit():
                continue
            hashtag_counts[tag.lower()] += 1
        for word in re.findall(r"[A-Za-z][A-Za-z0-9']{2,}", title.lower()):
            if word not in _STOPWORDS:
                keyword_counts[word] += 1
        if any(ord(ch) > 0x2100 for ch in title):
            emoji_titles += 1
        if "?" in title:
            question_titles += 1
        letters = [ch for ch in title if ch.isalpha()]
        if letters and sum(1 for ch in letters if ch.isupper()) / len(letters) > 0.6:
            caps_titles += 1
        if len(hooks) < 4 and title:
            hooks.append(title[:80])

    hashtags = [f"#{tag}" for tag, _ in hashtag_counts.most_common(15)]
    keywords = [word for word, _ in keyword_counts.most_common(20)]
    total = max(1, len(videos))
    top_kw = ", ".join(keywords[:6]) if keywords else "action, funny, reaction"
    takeaways = (
        f"Top Shorts average {round(sum(title_lengths) / total, 1) if title_lengths else 6} words, "
        f"focus on {top_kw}, and use punchy hooks ({round(emoji_titles / total * 100)}% emoji, "
        f"{round(question_titles / total * 100)}% questions)."
    )
    stats = {
        "videos_analyzed": len(videos),
        "avg_title_words": round(sum(title_lengths) / total, 1) if title_lengths else 0,
        "emoji_title_pct": round(emoji_titles / total * 100),
        "question_title_pct": round(question_titles / total * 100),
        "all_caps_title_pct": round(caps_titles / total * 100),
        "viral_takeaways": takeaways,
        "sample_hooks": hooks,
    }
    return hashtags, keywords, stats


def _merge_fallback(hashtags: list[str], keywords: list[str]) -> tuple[list[str], list[str]]:
    merged_tags = list(dict.fromkeys(hashtags + CURATED_FALLBACK["trending_hashtags"]))[:15]
    merged_keywords = list(dict.fromkeys(keywords + CURATED_FALLBACK["trending_keywords"]))[:20]
    return merged_tags, merged_keywords


def get_trending_context(game_name: str, cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Return cached live trends or fetch fresh ones (Google Trends + YouTube Shorts)."""
    ensure_dirs()
    t_cfg = cfg.get("trends", {})
    ttl_minutes = float(t_cfg.get("cache_minutes", 180))
    geo = str(t_cfg.get("geo", "IN")).upper()
    limit = int(t_cfg.get("max_videos", 15))
    queries = list(t_cfg.get("search_queries") or [f"{game_name} shorts", f"{game_name} hindi shorts"])

    cached: dict[str, Any] | None = None
    if TRENDS_CACHE_PATH.exists():
        try:
            cached = json.loads(TRENDS_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            cached = None

    if cached and not force and cached.get("fetched_ts", 0):
        age_min = (datetime.now(timezone.utc).timestamp() - float(cached.get("fetched_ts", 0))) / 60.0
        if age_min < ttl_minutes:
            cached["stale"] = False
            cached["cache_age_minutes"] = round(age_min, 1)
            return cached

    try:
        google = _google_trends(geo)
        videos = _youtube_shorts(queries, limit)
        hashtags, keywords, stats = _analyze_videos(videos)
        hashtags, keywords = _merge_fallback(hashtags, keywords)
        ctx = {
            "game": game_name,
            "geo": geo,
            "fetched_at": _now(),
            "fetched_ts": datetime.now(timezone.utc).timestamp(),
            "google_trends": google,
            "top_videos": videos[:12],
            "trending_hashtags": hashtags,
            "trending_keywords": keywords,
            "title_stats": stats,
            "offline": False,
            "stale": False,
            "cache_age_minutes": 0,
        }
        if not videos and not google:
            ctx["offline"] = True
        TRENDS_CACHE_PATH.write_text(json.dumps(ctx, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(
            "Trend research updated: %d Google trends, %d Shorts, %d hashtags.",
            len(google), len(videos), len(hashtags),
        )
        return ctx
    except Exception as exc:
        logger.warning("Trend research failed (%s); using cached/curated data.", exc)
        if cached:
            cached["stale"] = True
            return cached
        fallback = dict(CURATED_FALLBACK)
        fallback.update({"game": game_name, "geo": geo, "fetched_at": _now(), "fetched_ts": 0})
        return fallback


def context_for_prompt(trend: dict[str, Any], max_chars: int = 1800) -> str:
    """Compact prompt block describing current live trends."""
    if not trend:
        return ""
    tags = " ".join(trend.get("trending_hashtags", [])[:12])
    keywords = ", ".join(trend.get("trending_keywords", [])[:12])
    google = ", ".join(trend.get("google_trends", [])[:8]) or "none"
    videos = trend.get("top_videos", [])[:6]
    lines = [
        "LIVE TREND RESEARCH (checked before writing this title):",
        f"- Trending hashtags right now: {tags}",
        f"- Trending title keywords: {keywords}",
        f"- Google Trends (gaming): {google}",
    ]
    stats = trend.get("title_stats") or {}
    if stats:
        lines.append(
            "- Winning title shape: about {avg_title_words} words, {emoji_title_pct}% use emoji, "
            "{question_title_pct}% use a question hook, {all_caps_title_pct}% use CAPS.".format(**stats)
        )
        if stats.get("viral_takeaways"):
            lines.append(f"- Why these videos go viral: {stats['viral_takeaways']}")
    if videos:
        lines.append("- Top performing Shorts right now (learn what makes them viral & reuse their tags/topics in captions & SEO):")
        for video in videos:
            lines.append(f"  * {video.get('title', '')} ({video.get('views', 0):,} views)")
    if trend.get("offline"):
        lines.append("- Offline fallback: use these evergreen patterns, they are still valid.")
    text = "\n".join(lines)
    return text[:max_chars]


def trend_summary(trend: dict[str, Any]) -> dict[str, Any]:
    """UI-friendly summary for the Trend Pulse panel."""
    return {
        "fetched_at": trend.get("fetched_at", ""),
        "stale": bool(trend.get("stale", False)),
        "offline": bool(trend.get("offline", False)),
        "cache_age_minutes": trend.get("cache_age_minutes", 0),
        "google_trends": trend.get("google_trends", [])[:8],
        "hashtags": trend.get("trending_hashtags", [])[:12],
        "keywords": trend.get("trending_keywords", [])[:12],
        "title_stats": trend.get("title_stats", {}),
        "top_videos": [
            {
                "title": v.get("title", ""),
                "views": v.get("views", 0),
                "url": v.get("url", ""),
            }
            for v in trend.get("top_videos", [])[:6]
        ],
    }