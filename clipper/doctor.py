"""Doctor command: checks every part of the clipper and explains fixes in plain words."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from .config import (
    CLIPS_DIR,
    MODELS_DIR,
    ROOT_DIR,
    SEO_CACHE_PATH,
    TRENDS_CACHE_PATH,
    VIRAL_MEMORY_PATH,
    get_secret,
    load_config,
)
from .store import list_clips
from .face_detect import YUNET_MIN_BYTES, YUNET_MODEL_PATH, download_model
from .obs_client import OBSBridge
from .youtube_upload import check_youtube_auth


def _status(ok: bool, label: str, detail: str, fix: str = "") -> bool:
    badge = "[ OK ]" if ok else "[FIX ]"
    print(f"{badge} {label}: {detail}")
    if not ok and fix:
        print(f"       -> How to fix: {fix}")
    return ok


def run_doctor(download_model: bool = False) -> int:
    """Run all system, GPU, Whisper, OBS, Gemini, and YouTube checks."""
    print("=" * 64)
    print("GTA 6 AI CLIPPER - DOCTOR CHECK")
    print("=" * 64)
    all_ok = True

    # 1. Python & local venv
    in_venv = str(ROOT_DIR / ".venv").lower() in sys.executable.lower()
    all_ok &= _status(
        sys.version_info >= (3, 10) and in_venv,
        "Python & local .venv",
        f"{sys.version.split()[0]} ({sys.executable})",
        "Run using start-clipper.bat or D:\\auto clips\\.venv\\Scripts\\python.exe",
    )

    # 2. FFmpeg + libass
    ffmpeg_path = shutil.which("ffmpeg")
    has_libass = False
    if ffmpeg_path:
        ver = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        has_libass = "--enable-libass" in ver.stdout
    all_ok &= _status(
        bool(ffmpeg_path and has_libass),
        "FFmpeg (with libass)",
        ffmpeg_path or "Not found on PATH",
        "Install FFmpeg full build (with libass) and add it to PATH.",
    )

    # 3. GPU / CUDA
    cuda_ok = False
    gpu_name = "CPU only"
    try:
        import torch  # type: ignore

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        gpu_name = f"torch import error: {exc}"
    _status(
        cuda_ok,
        "NVIDIA GPU (CUDA)",
        gpu_name,
        "No CUDA GPU detected; Whisper will run on CPU using large-v3-turbo.",
    )

    # 4. Config & free disk space
    cfg = load_config()
    free_gb = shutil.disk_usage(ROOT_DIR).free / (1024**3)
    all_ok &= _status(
        free_gb >= 10.0,
        "Disk space on D:",
        f"{free_gb:.1f} GB free",
        "Free at least 10 GB on D: for the 3 GB speech model and 7-day raw replays.",
    )

    # 5. Speech model
    target_model = cfg.get("whisper", {}).get("model", "large-v3" if cuda_ok else "large-v3-turbo")
    if not cuda_ok and target_model == "large-v3":
        target_model = "large-v3-turbo"
    cached_dirs = list(MODELS_DIR.glob(f"*faster-whisper*{target_model}*"))
    if not cached_dirs and download_model:
        print(f"Downloading faster-whisper '{target_model}' into {MODELS_DIR} (~3 GB)...")
        from faster_whisper import WhisperModel  # type: ignore

        WhisperModel(target_model, device="cuda" if cuda_ok else "cpu", compute_type="float16" if cuda_ok else "int8", download_root=str(MODELS_DIR))
        cached_dirs = list(MODELS_DIR.glob(f"*faster-whisper*{target_model}*"))
    _status(
        bool(cached_dirs),
        f"Whisper model ({target_model})",
        f"Cached in {MODELS_DIR}" if cached_dirs else "Not downloaded yet (will auto-download on first run, or run: start-clipper.bat doctor --download-model)",
        "Run: start-clipper.bat doctor --download-model",
    )

    # 6. OBS WebSocket + Replay Folder
    obs_pwd = get_secret("OBS_PASSWORD")
    obs = OBSBridge(cfg)
    obs_ok = obs.connect() if obs_pwd else False
    _status(
        obs_ok,
        "OBS WebSocket",
        f"Connected to {obs.host}:{obs.port}" if obs_ok else (obs.last_error or "OBS_PASSWORD missing in .env or OBS not open"),
        "Open OBS -> Tools -> WebSocket Server Settings (port 4455, enable auth), put password in .env as OBS_PASSWORD=...",
    )
    if obs_ok:
        _status(obs.mic_found, "OBS Mic Source", cfg["obs"]["mic_source"], f"Available inputs: {', '.join(obs.list_inputs())}")
        _status(obs.game_found, "OBS Game Audio", cfg["obs"]["game_audio_source"], f"Available inputs: {', '.join(obs.list_inputs())}")
        _status(obs.replay_buffer_active, "OBS Replay Buffer", "Active" if obs.replay_buffer_active else "Stopped", "Click 'Start Replay Buffer' in OBS.")
        obs.close()

    raw_rf = str(cfg.get("obs", {}).get("replay_folder", "")).strip()
    replay_folder = Path(raw_rf).expanduser() if raw_rf else None
    _status(
        bool(replay_folder and replay_folder.exists()),
        "OBS Replay Folder",
        str(replay_folder) if replay_folder else "Not set in config.toml",
        "Set [obs] replay_folder in config.toml to the folder where OBS saves replays.",
    )

    # 7. Gemini API Key
    gem_key = get_secret("GEMINI_API_KEY")
    gem_ok = False
    gem_detail = "GEMINI_API_KEY missing in .env"
    if gem_key:
        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=gem_key)
            models = [m.name.replace("models/", "") for m in client.models.list() if "flash" in (m.name or "").lower()]
            gem_ok = len(models) > 0
            gem_detail = f"Valid ({len(models)} Flash models available, e.g. {models[0] if models else 'none'})"
        except Exception as exc:
            gem_detail = f"Key error: {exc}"
    _status(
        gem_ok,
        "Gemini API Key",
        gem_detail,
        "Get a key at https://aistudio.google.com/apikey and paste it in .env under GEMINI_API_KEY=. Enable billing for live streams.",
    )

    # 8. YouTube OAuth
    yt_ok, yt_msg = check_youtube_auth()
    _status(
        yt_ok,
        "YouTube Upload (Private)",
        yt_msg,
        "Put youtube_client.json in D:\\auto clips and run: start-clipper.bat youtube-auth",
    )

    # 9. Face auto-detect (Task 7)
    cv2_version = "not installed"
    face_model_ok = False
    try:
        import cv2  # type: ignore

        cv2_version = getattr(cv2, "__version__", "unknown")
        if YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size >= YUNET_MIN_BYTES:
            face_model_ok = True
        else:
            face_model_ok = download_model() is not None
    except Exception as exc:
        cv2_version = f"import error: {exc}"
    _status(
        face_model_ok,
        f"Face auto-detect (OpenCV {cv2_version})",
        "Ready" if face_model_ok else "Model missing",
        "Connect to the internet once so the 230 KB face model can download, or drag the facecam box manually in the UI.",
    )

    # 10. Trend research cache (Task 2 + Task 6, non-critical)
    if TRENDS_CACHE_PATH.exists():
        trend_detail = f"Cached research at {TRENDS_CACHE_PATH}"
    else:
        trend_detail = "No cache yet; the first clip run will fetch Google Trends + YouTube Shorts (works offline with fallback)"
    _status(True, "Trend research", trend_detail)

    # 11. Viral memory (Task 4, non-critical)
    if VIRAL_MEMORY_PATH.exists():
        try:
            import json as _json

            mem = _json.loads(VIRAL_MEMORY_PATH.read_text(encoding="utf-8"))
            memory_detail = f"{len(mem.get('clips', []))} learned clips, {len(mem.get('lessons', []))} lessons"
        except Exception:
            memory_detail = "Memory file exists but could not be parsed; it will be rebuilt"
    else:
        memory_detail = "Empty (learns automatically from every 8+/10 clip)"
    _status(True, "Viral memory", memory_detail)

    # 12. Storage retention (auto-delete + manual clean)
    storage = cfg.get("storage", {})
    retention_days = int(storage.get("clip_retention_days", 7))
    clips = list_clips()
    clip_bytes = 0
    for clip in clips:
        out = str(clip.get("output_path", "") or "")
        if out:
            try:
                clip_bytes += Path(out).stat().st_size
            except OSError:
                pass
    active = [c for c in clips if c.get("status") != "archived"]
    _status(
        True,
        "Storage",
        f"{len(active)} clip(s), {clip_bytes / (1024**3):.2f} GB rendered | auto-delete after {retention_days} days"
        f" | uploaded clips keep their record, local files are purged",
    )

    # 13. SEO tags learned from high-view videos (Task 1)
    seo_cfg = cfg.get("seo", {})
    if not bool(seo_cfg.get("enabled", True)):
        _status(True, "SEO tags", "disabled in config.toml [seo] enabled = false")
    elif SEO_CACHE_PATH.exists():
        try:
            import json as _json
            from datetime import datetime as _dt
            from datetime import timezone as _tz

            prof = _json.loads(SEO_CACHE_PATH.read_text(encoding="utf-8"))
            age_h = 0.0
            if prof.get("fetched_ts"):
                age_h = (_dt.now(_tz.utc).timestamp() - float(prof["fetched_ts"])) / 3600.0
            _status(
                True,
                "SEO tags",
                f"{len(prof.get('top_tags', []))} proven tags from {int(prof.get('videos_analyzed', 0) or 0)} high-view videos"
                f" | refreshed {age_h:.1f}h ago | cache {int(seo_cfg.get('cache_hours', 24))}h",
            )
        except Exception:
            _status(False, "SEO tags", "Cache file exists but is unreadable", "Run: clipper seo --refresh")
    else:
        _status(
            True,
            "SEO tags",
            "Not built yet - captions use evergreen fallback tags until the first run",
            "Run: clipper seo --refresh (or it fills itself on the next clip)",
        )

    # 14. Auto-upload shortlist (Task 2)
    try:
        from .pipeline import build_upload_plan

        plan = build_upload_plan(cfg)
        _status(
            True,
            "Auto-upload",
            f"top {plan['limit']} by rank, floor {plan['floor']}/10"
            f" | {plan['eligible']} eligible, {plan['skipped_below_floor']} below floor,"
            f" {plan['skipped_uploaded']} already uploaded",
        )
    except Exception as exc:
        _status(False, "Auto-upload", f"Could not build the shortlist: {exc}", "Check data/clips.json")

    print("=" * 64)
    return 0 if all_ok else 1
