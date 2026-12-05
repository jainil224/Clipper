"""CLI entry point for GTA 6 AI Clipper."""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .doctor import run_doctor
from .pipeline import (
    build_upload_plan,
    process_old_stream,
    rerank_legacy,
    upload_ranked_clips,
)
from .seo_tags import context_for_prompt as seo_context_for_prompt
from .seo_tags import get_seo_profile, seo_summary
from .store import cleanup_clips, migrate_clips, setup_logging
from .trends import context_for_prompt, get_trending_context, trend_summary
from .viral_memory import build_memory_context, memory_stats
from .web_app import start_server
from .youtube_upload import run_youtube_login


def _force_utf8_console() -> None:
    """Windows consoles default to cp1252, which crashes on emoji/Devanagari output."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8_console()
    parser = argparse.ArgumentParser(prog="clipper", description="GTA 6 AI Clipper")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("run", help="Start live watcher and local review page (127.0.0.1:8770)")

    doc = sub.add_parser("doctor", help="Check Python, GPU, FFmpeg, Whisper, OBS, Gemini, and YouTube")
    doc.add_argument("--download-model", action="store_true", help="Download faster-whisper model into D:\\auto clips\\models")

    sub.add_parser("youtube-auth", help="Log in to YouTube Data API v3 via browser")

    proc = sub.add_parser("process", help="Run clipper on an old stream recording or YouTube URL")
    proc.add_argument("source", help="Local video path or YouTube URL")
    proc.add_argument(
        "--clips",
        type=int,
        default=0,
        help="Candidate clip count (0 = automatic, based on video length)",
    )

    trends = sub.add_parser("trends", help="Show live trend research for titles/tags")
    trends.add_argument("--refresh", action="store_true", help="Force a fresh Google Trends + YouTube Shorts check")

    sub.add_parser("memory", help="Show what the viral memory has learned so far")

    sub.add_parser("clean", help="Delete clips older than storage.clip_retention_days right now")

    sub.add_parser("rerank", help="Apply the honest ranking + batch quota to old clips scored by the previous prompt")

    seo = sub.add_parser("seo", help="Show the SEO tags learned from high-view GTA videos")
    seo.add_argument("--refresh", action="store_true", help="Re-read the tags of high-view videos now")

    up = sub.add_parser("upload-top", help="Upload the best-ranked ready clips as PRIVATE")
    up.add_argument("--n", type=int, default=0, help="How many clips (0 = youtube.auto_upload_top_n)")
    up.add_argument("--dry-run", action="store_true", help="Only print the shortlist, upload nothing")

    args = parser.parse_args(argv)
    cmd = args.cmd or "run"
    if cmd in ("run", "process", "trends", "memory", "clean", "rerank", "seo", "upload-top"):
        migrate_clips()

    if cmd == "doctor":
        return run_doctor(download_model=getattr(args, "download_model", False))
    if cmd == "youtube-auth":
        run_youtube_login()
        return 0
    if cmd == "process":
        setup_logging()
        cfg = load_config()
        results = process_old_stream(args.source, cfg, max_clips=args.clips)
        print(f"Done! Created {len(results)} clips. Open start-clipper.bat to review them.")
        return 0
    if cmd == "trends":
        cfg = load_config()
        game_name = cfg.get("stream", {}).get("game_name", "GTA 6")
        trend = get_trending_context(game_name, cfg, force=bool(args.refresh))
        summary = trend_summary(trend)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print()
        print(context_for_prompt(trend))
        return 0
    if cmd == "clean":
        cfg = load_config()
        storage = cfg.get("storage", {})
        result = cleanup_clips(
            retention_days=int(storage.get("clip_retention_days", 7)),
            keep_uploaded=bool(storage.get("keep_uploaded_clips", True)),
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if cmd == "rerank":
        cfg = load_config()
        result = rerank_legacy(cfg)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    if cmd == "seo":
        cfg = load_config()
        game_name = cfg.get("stream", {}).get("game_name", "GTA 6")
        profile = get_seo_profile(game_name, cfg, force=bool(args.refresh))
        print(json.dumps(seo_summary(profile), indent=2, ensure_ascii=False))
        print()
        print(seo_context_for_prompt(profile))
        return 0
    if cmd == "upload-top":
        cfg = load_config()
        plan = build_upload_plan(cfg, limit=(args.n or None))
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        if args.dry_run:
            return 0
        if not plan["selected"]:
            print("Nothing clears the upload floor right now.")
            return 0
        result = upload_ranked_clips(cfg, limit=(args.n or None))
        print(json.dumps({"uploaded": result["uploaded"], "failed": result["failed"]}, indent=2, ensure_ascii=False))
        return 0
    if cmd == "memory":
        print(json.dumps(memory_stats(), indent=2, ensure_ascii=False))
        print()
        print(build_memory_context())
        return 0
    if cmd == "run":
        start_server()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())