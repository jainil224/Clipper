"""Cut phase: 1080x1920 FFmpeg render, facecam-safe gameplay crop, ASS word-by-word captions, -14 LUFS."""

from __future__ import annotations

import json
import logging
import random
import re
import subprocess
from pathlib import Path
from typing import Any

from .config import CLIPS_DIR, DATA_DIR, LOOKS_DIR, ensure_dirs

DEFAULT_FACECAM_FILE = DATA_DIR / "facecam_default.json"
DEFAULT_GAMEPLAY_FILE = DATA_DIR / "gameplay_default.json"

logger = logging.getLogger("clipper")

SWEAR_PATTERNS = [
    r"\bfuck\w*\b",
    r"\bshit\w*\b",
    r"\bbitch\w*\b",
    r"\basshole\w*\b",
    r"\bbhenchod\b",
    r"\bmadarchod\b",
    r"\bchutiya\w*\b",
    r"\bgandu\w*\b",
    r"\bloda\w*\b",
    r"\bharami\w*\b",
    r"\bsaala\w*\b",
]

POWER_WORDS: set[str] = {
    "kill", "wipe", "clutch", "headshot", "police", "cops", "chori", "loot",
    "heist", "boom", "crash", "chase", "busted", "wasted", "mission", "boss",
    "gunfight", "bhai", "abe", "arre", "kya", "pagal", "crazy", "insane",
    "bro", "wtf", "omg", "op", "dead", "rip", "barbaad", "khatam", "bacha",
    "bhag", "maro", "gaya", "gayi", "loota", "paisa", "cash", "scam", "wait",
    "ending", "greedy", "full", "lobby", "stunt", "epic",
}


def _is_power_word(word: str) -> bool:
    """Return True if word is a high-emotion/action Hinglish or English power word."""
    raw = word.strip()
    if not raw:
        return False
    if raw.endswith("!") or raw.endswith("?!"):
        return True
    cleaned = re.sub(r"[^a-zA-Z0-9]", "", raw)
    if len(cleaned) >= 3 and cleaned.isupper():
        return True
    return cleaned.lower() in POWER_WORDS


def censor_word(word: str) -> str:
    """Replace swear words with first letter + stars."""
    out = word
    for pat in SWEAR_PATTERNS:
        out = re.sub(
            pat,
            lambda m: m.group(0)[0] + "*" * max(2, len(m.group(0)) - 1),
            out,
            flags=re.IGNORECASE,
        )
    return out


def list_looks() -> list[dict[str, Any]]:
    """Return available look presets from looks/*.json."""
    ensure_dirs()
    looks: list[dict[str, Any]] = []
    for p in sorted(LOOKS_DIR.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            data["id"] = p.stem
            looks.append(data)
        except Exception:
            pass
    return looks


def load_look(look_id: str | None = None) -> dict[str, Any]:
    """Load a specific look preset or pick one at random."""
    looks = list_looks()
    if not looks:
        return {
            "id": "default",
            "name": "Default",
            "font": "Impact",
            "font_size": 72,
            "primary_color": "#FFFFFF",
            "highlight_color": "#00FF99",
            "outline_color": "#000000",
            "outline_width": 5,
            "shadow": 2,
            "game_zoom": 1.1,
            "face_zoom": 1.0,
        }
    if look_id:
        for lk in looks:
            if lk["id"] == look_id:
                return lk
    return random.choice(looks)


def _hex_to_ass(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return "&H00FFFFFF"
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H00{b}{g}{r}".upper()


def _fmt_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def write_ass_subtitles(
    captions: list[dict[str, Any]],
    ass_path: Path,
    look: dict[str, Any],
    trim_start: float,
    handle: str,
    game_name: str,
    game_tag_seconds: float = 2.0,
    censor: bool = True,
    time_offset: float = 0.0,
    teaser_dur: float = 0.0,
    teaser_cut_start: float | None = None,
    teaser_cut_end: float | None = None,
    teaser_text: str = "WAIT FOR THIS...",
    teaser_reveal_text: str = "EARLIER...",
    out_duration: float = 0.0,
    hook_text: str = "",
    hook_seconds: float = 2.2,
) -> None:
    """Generate ASS subtitle file: 2-3 words at a time, spoken word highlighted, handle + game tag."""
    font = look.get("font", "Impact")
    size = int(look.get("font_size", 72))
    primary = _hex_to_ass(look.get("primary_color", "#FFFFFF"))
    highlight = _hex_to_ass(look.get("highlight_color", "#00FF99"))
    power_color = _hex_to_ass(look.get("power_color", "#FFDE59"))
    outline = _hex_to_ass(look.get("outline_color", "#000000"))
    outline_w = int(look.get("outline_width", 5))
    shadow = int(look.get("shadow", 2))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},{primary},{highlight},{outline},&H64000000,-1,0,0,0,100,100,0,0,1,{outline_w},{shadow},5,80,80,820,1
Style: Handle,Arial,34,&H88FFFFFF,&H88FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,1,2,40,40,140,1
Style: Tag,Arial,32,&H00FFFFFF,&H00FFFFFF,&H00000000,&HAA000000,-1,0,0,0,100,100,0,0,3,6,0,7,50,50,150,1
Style: Teaser,Arial,44,&H003CFFBB,&H003CFFBB,&H00000000,&HCC09090B,-1,0,0,0,100,100,0,0,3,10,0,8,50,50,180,1
Style: Hook,{font},52,&H000B0909,&H000B0909,&H003CFFB8,&H003CFFB8,-1,0,0,0,100,100,0,0,3,12,0,8,50,50,235,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    if handle:
        events.append(f"Dialogue: 1,0:00:00.00,0:05:00.00,Handle,,0,0,0,,{handle}")
    clean_hook = re.sub(r"[{}#\r\n]+", " ", str(hook_text or "")).strip()[:36]
    if teaser_dur > 0:
        teaser_line = re.sub(r"[{}\r\n]+", " ", str(teaser_text or "")).strip()[:40] or "WAIT FOR THIS..."
        reveal_line = re.sub(r"[{}\r\n]+", " ", str(teaser_reveal_text or "")).strip()[:40] or "EARLIER..."
        reveal_hold = max(0.6, min(1.4, teaser_dur * 0.7))
        events.append(
            f"Dialogue: 3,0:00:00.00,{_fmt_ass_time(teaser_dur)},Teaser,,0,0,0,, {teaser_line} "
        )
        events.append(
            f"Dialogue: 3,{_fmt_ass_time(teaser_dur)},{_fmt_ass_time(teaser_dur + reveal_hold)},Teaser,,0,0,0,, {reveal_line} "
        )
    elif clean_hook and hook_seconds > 0:
        events.append(
            f"Dialogue: 3,0:00:00.00,{_fmt_ass_time(hook_seconds)},Hook,,0,0,0,,{{\\fad(120,180)}} {clean_hook} "
        )
    elif game_name and game_tag_seconds > 0:
        events.append(f"Dialogue: 2,0:00:00.00,{_fmt_ass_time(game_tag_seconds)},Tag,,0,0,0,, {game_name.upper()} ")

    # Shift caption timings relative to trim_start (plus any teaser offset) and group 2-3 words at a time
    cut_s = float(teaser_cut_start) - trim_start if teaser_cut_start is not None else None
    cut_e = float(teaser_cut_end) - trim_start if teaser_cut_end is not None else None
    moving = cut_s is not None and cut_e is not None and cut_e > cut_s

    rel_words = []
    for item in captions:
        s = float(item.get("start", 0)) - trim_start
        e = float(item.get("end", 0)) - trim_start
        if e <= 0:
            continue
        w = str(item.get("word", "")).strip().replace("{", "").replace("}", "")
        if not w:
            continue
        if censor:
            w = censor_word(w)
        if moving:
            # Words inside the moved teaser window already play at 0:00, so they
            # are dropped from the body track. Words before the window shift
            # right by the teaser length; words after it keep their timing.
            if s >= cut_s - 0.02 and s < cut_e - 0.02:
                continue
            shift = time_offset if s < cut_s else 0.0
        else:
            shift = time_offset
        start = max(0.0, s) + shift
        end = max(0.05, e) + shift
        if out_duration > 0.0:
            if start >= out_duration - 0.05:
                continue
            end = min(end, out_duration - 0.02)
        rel_words.append({
            "word": w,
            "power": _is_power_word(w),
            "start": start,
            "end": end,
        })

    chunk_size = 3
    for i in range(0, len(rel_words), chunk_size):
        chunk = rel_words[i : i + chunk_size]
        for active_idx, active_w in enumerate(chunk):
            seg_start = active_w["start"]
            seg_end = (
                chunk[active_idx + 1]["start"]
                if active_idx + 1 < len(chunk)
                else max(active_w["end"], seg_start + 0.15)
            )
            if seg_end <= seg_start:
                seg_end = seg_start + 0.12
            parts = []
            for j, cw in enumerate(chunk):
                if j == active_idx:
                    parts.append(f"{{\\c{highlight}\\fscx112\\fscy112}}{cw['word']}{{\\fscx100\\fscy100\\c{primary}}}")
                elif cw.get("power"):
                    parts.append(f"{{\\c{power_color}}}{cw['word']}{{\\c{primary}}}")
                else:
                    parts.append(cw["word"])
            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{_fmt_ass_time(seg_start)},{_fmt_ass_time(seg_end)},Cap,,0,0,0,,{line_text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def _probe_streams(video_path: Path) -> tuple[bool, bool]:
    """Return (has_video, has_audio) for a media file."""
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        lines = {ln.strip().lower() for ln in res.stdout.splitlines() if ln.strip()}
        return ("video" in lines, "audio" in lines)
    except Exception:
        return (True, True)


def _probe_video_size(video_path: Path) -> tuple[int, int]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    try:
        w_s, h_s = res.stdout.strip().split("x")
        return int(w_s), int(h_s)
    except Exception:
        return 1920, 1080


def _compute_gameplay_crop(
    src_w: int,
    src_h: int,
    facecam: dict[str, float] | None,
    zoom: float,
    panel_aspect: float = 1080.0 / 960.0,
) -> tuple[int, int, int, int]:
    """Compute a gameplay crop matching the top panel's exact aspect ratio.

    The panel is 1080 wide and (1920 - facecam_panel_height) tall, so the aspect
    moves with the configured panel height. Cropping to that aspect up front keeps
    the final scale close to 1:1, which is what keeps gameplay HD.
    """
    aspect = max(0.45, min(2.4, float(panel_aspect)))
    crop_h = max(200, int(src_h / max(1.0, zoom)))
    crop_w = min(src_w, int(crop_h * aspect))
    cx = (src_w - crop_w) // 2
    cy = (src_h - crop_h) // 2

    if facecam and facecam.get("width", 0) > 0 and facecam.get("height", 0) > 0:
        fx, fy = facecam["x"], facecam["y"]
        fw, fh = facecam["width"], facecam["height"]
        # Slide gameplay crop horizontally away from the facecam box
        if fx + fw / 2 > src_w / 2:
            # Facecam is on the right -> anchor gameplay crop to the left
            cx = max(0, min(cx, int(fx) - crop_w))
            if cx < 0:
                cx = 0
        else:
            # Facecam is on the left -> anchor gameplay crop to the right
            cx = min(src_w - crop_w, max(cx, int(fx + fw)))

    return crop_w, crop_h, max(0, cx), max(0, cy)


def _has_nvenc() -> bool:
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def render_short(
    clip_id: str,
    raw_path: Path,
    captions: list[dict[str, Any]],
    cfg: dict[str, Any],
    trim_start: float = 0.0,
    trim_end: float = 0.0,
    look_id: str | None = None,
    facecam_bounds: dict[str, float] | None = None,
    facecam_zoom: float | None = None,
    gameplay_bounds: dict[str, float] | None = None,
    teaser_rel_start: float | None = None,
    teaser_dur: float = 1.6,
    teaser_mode: str | None = None,
    hook_text: str = "",
    seamless_loop: bool | None = None,
) -> tuple[Path, str]:
    """Render vertical 1080x1920 Short with gameplay top, facecam bottom, captions, and -14 LUFS."""
    ensure_dirs()
    r_cfg = cfg.get("render", {})
    s_cfg = cfg.get("stream", {})
    look = load_look(look_id)

    ass_path = CLIPS_DIR / f"{clip_id}.ass"
    out_path = CLIPS_DIR / f"{clip_id}.mp4"

    body_dur = max(0.0, float(trim_end) - float(trim_start))
    want_mode = str(teaser_mode or r_cfg.get("teaser_mode", "move") or "move").lower()
    if want_mode not in ("move", "duplicate"):
        want_mode = "move"
    use_teaser = teaser_rel_start is not None and teaser_dur > 0.2 and body_dur > 2.5
    t_abs_start = 0.0
    t_abs_end = 0.0
    teaser_mode_used = want_mode
    if use_teaser:
        t_abs_start = float(trim_start) + max(0.0, float(teaser_rel_start))
        t_abs_end = t_abs_start + float(teaser_dur)
        if t_abs_end > float(trim_end) - 0.4 or t_abs_start < float(trim_start) + 0.2:
            use_teaser = False
        elif want_mode == "move" and (
            t_abs_start - float(trim_start) < 1.2
            or float(trim_end) - t_abs_end < 1.2
        ):
            # Moving a scene that sits on a clip edge would destroy the hook or
            # the loop seam, so fall back to the non-destructive flash copy.
            teaser_mode_used = "duplicate"
    t_offset = float(teaser_dur) if use_teaser else 0.0
    move_cut = bool(use_teaser and teaser_mode_used == "move")
    out_dur = body_dur if move_cut else (body_dur + t_offset if use_teaser else body_dur)
    use_hook = bool(r_cfg.get("hook_overlay_enabled", True))
    hook_sec = float(r_cfg.get("hook_overlay_seconds", 2.2))

    write_ass_subtitles(
        captions=captions,
        ass_path=ass_path,
        look=look,
        trim_start=trim_start,
        handle=s_cfg.get("handle", ""),
        game_name=s_cfg.get("game_name", "GTA 6"),
        game_tag_seconds=float(r_cfg.get("game_tag_seconds", 2.0)),
        censor=bool(r_cfg.get("censor_swear_words", True)),
        time_offset=t_offset,
        teaser_dur=t_offset,
        teaser_cut_start=(t_abs_start if move_cut else None),
        teaser_cut_end=(t_abs_end if move_cut else None),
        teaser_text=str(r_cfg.get("teaser_text", "WAIT FOR THIS...")),
        teaser_reveal_text=str(r_cfg.get("teaser_reveal_text", "EARLIER...")),
        out_duration=out_dur,
        hook_text=hook_text if use_hook else "",
        hook_seconds=hook_sec,
    )

    has_video, has_audio = _probe_streams(raw_path)
    if not has_video:
        raise RuntimeError(f"Source file has no video stream: {raw_path}")

    src_w, src_h = _probe_video_size(raw_path)
    has_facecam = bool(cfg.get("obs", {}).get("has_facecam", True))
    if facecam_bounds and "x_pct" in facecam_bounds:
        facecam_bounds = {
            "x": src_w * float(facecam_bounds["x_pct"]),
            "y": src_h * float(facecam_bounds["y_pct"]),
            "width": src_w * float(facecam_bounds["w_pct"]),
            "height": src_h * float(facecam_bounds["h_pct"]),
        }
    elif has_facecam and not facecam_bounds and DEFAULT_FACECAM_FILE.exists():
        try:
            saved = json.loads(DEFAULT_FACECAM_FILE.read_text(encoding="utf-8"))
            if "x_pct" in saved:
                facecam_bounds = {
                    "x": src_w * float(saved["x_pct"]),
                    "y": src_h * float(saved["y_pct"]),
                    "width": src_w * float(saved["w_pct"]),
                    "height": src_h * float(saved["h_pct"]),
                }
                # Task 7: remember the saved zoom too, not just the saved box.
                if facecam_zoom is None and saved.get("facecam_zoom"):
                    facecam_zoom = float(saved["facecam_zoom"])
        except Exception:
            pass
    if has_facecam and not facecam_bounds:
        # Sensible default top-right facecam fallback (inset inside webcam frame)
        facecam_bounds = {
            "x": src_w * 0.805,
            "y": src_h * 0.135,
            "width": src_w * 0.175,
            "height": src_h * 0.185,
        }

    # FFmpeg subtitles filter requires escaping colons & backslashes on Windows
    ass_escaped = str(ass_path).replace("\\", "/").replace(":", "\\:")

    gp_rect = gameplay_bounds
    if not gp_rect and DEFAULT_GAMEPLAY_FILE.exists():
        try:
            gp_rect = json.loads(DEFAULT_GAMEPLAY_FILE.read_text(encoding="utf-8"))
        except Exception:
            gp_rect = None

    # Task 6 (facecam clarity): the facecam source is small (~400 px wide), so
    # every extra pixel of face panel height costs sharpness. A shorter face panel
    # (default 720 instead of 960) drops the upscale from ~3.9x to ~2.9x and gives
    # the gameplay panel more room, so the game also stays HD.
    panel_h = int(r_cfg.get("facecam_panel_height", 840) or 840)
    panel_h = max(480, min(1200, panel_h))
    panel_h = panel_h + (panel_h % 2)
    game_h = 1920 - panel_h
    panel_aspect = 1080.0 / float(panel_h)
    game_aspect = 1080.0 / float(game_h)

    if has_facecam and facecam_bounds:
        if gp_rect and "x_pct" in gp_rect:
            gw = max(128, min(src_w, int(src_w * float(gp_rect["w_pct"]))))
            gh = max(128, min(src_h, int(src_h * float(gp_rect["h_pct"]))))
            gx = max(0, min(src_w - gw, int(src_w * float(gp_rect["x_pct"]))))
            gy = max(0, min(src_h - gh, int(src_h * float(gp_rect["y_pct"]))))
        else:
            game_zoom = float(look.get("game_zoom", 1.1))
            # Never crop the gameplay tighter than the game panel can display at
            # 1:1, otherwise the game itself gets upscaled and loses its HD edge.
            game_zoom = max(1.0, min(game_zoom, src_h / float(game_h)))
            gw, gh, gx, gy = _compute_gameplay_crop(
                src_w,
                src_h,
                facecam_bounds,
                game_zoom,
                game_aspect,
            )
        box_w = float(facecam_bounds["width"])
        box_h = float(facecam_bounds["height"])
        zoom = float(facecam_zoom if facecam_zoom is not None else look.get("face_zoom", 1.0))
        zoom = max(1.0, min(2.5, zoom))
        if zoom > 1.0:
            fw = max(64, int(box_w / zoom))
            fh = max(64, int(box_h / zoom))
            fx = int(float(facecam_bounds["x"]) + (box_w - fw) / 2.0)
            fy = int(float(facecam_bounds["y"]) + (box_h - fh) / 2.0)
        else:
            fw = max(64, int(box_w))
            fh = max(64, int(box_h))
            fx = int(facecam_bounds["x"])
            fy = int(facecam_bounds["y"])
        fx = max(0, min(src_w - fw, fx))
        fy = max(0, min(src_h - fh, fy))

        # Fit the facecam crop to the exact panel aspect in SOURCE pixels, so the
        # single scale pass is the only resampling the face goes through.
        if fw > fh * panel_aspect:
            new_w = max(16, (int(round(fh * panel_aspect)) // 2) * 2)
            if new_w < fw:
                fx = int(fx + (fw - new_w) / 2.0)
                fw = new_w
        else:
            new_h = max(16, (int(round(fw / panel_aspect)) // 2) * 2)
            if new_h < fh:
                fy = int(fy + (fh - new_h) / 2.0)
                fh = new_h
        fw = max(16, min(fw, src_w))
        fh = max(16, min(fh, src_h))
        fx = max(0, min(src_w - fw, fx))
        fy = max(0, min(src_h - fh, fy))

        # High-quality upscale (lanczos + full chroma interpolation) plus a
        # two-stage sharpen so the facecam keeps the crispness it can have.
        face_sharpen = max(0.0, min(1.0, float(r_cfg.get("face_sharpen", 0.7))))
        sharpen = ""
        if face_sharpen > 0.01:
            # unsharp restores the edge contrast the upscale removes; cas then
            # adds a light adaptive contrast pass on luma only (no colour fringing).
            amount = 0.35 + 1.25 * face_sharpen
            strength = 0.10 + 0.55 * face_sharpen
            sharpen = f",unsharp=5:5:{amount:.2f}:5:5:0.0,cas={strength:.2f}:planes=1"
        vf_complex = (
            f"[0:v]split=2[gsrc][fsrc];"
            f"[gsrc]crop={gw}:{gh}:{gx}:{gy},scale=1080:{game_h}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,crop=1080:{game_h},setsar=1[top];"
            f"[fsrc]crop={fw}:{fh}:{fx}:{fy},scale=1080:{panel_h}:flags=lanczos+accurate_rnd+full_chroma_int{sharpen},setsar=1[bot];"
            f"[top][bot]vstack=inputs=2,ass='{ass_escaped}'[vout]"
        )
    else:
        vf_complex = (
            f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int,crop=1080:1920,"
            f"ass='{ass_escaped}'[vout]"
        )

    target_lufs = float(r_cfg.get("target_lufs", -14.0))
    use_loop = bool(r_cfg.get("seamless_loop", True)) if seamless_loop is None else bool(seamless_loop)
    fade_s = max(0.02, min(0.25, float(r_cfg.get("loop_audio_fade_seconds", 0.08))))
    use_nvenc = bool(r_cfg.get("use_nvenc", True)) and _has_nvenc()
    x264_crf = max(12, min(30, int(r_cfg.get("x264_crf", 18))))
    nvenc_cq = max(12, min(34, int(r_cfg.get("nvenc_cq", 20))))
    nvenc_args = ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(nvenc_cq)]
    x264_args = ["-c:v", "libx264", "-preset", "medium", "-crf", str(x264_crf)]
    vcodec = nvenc_args if use_nvenc else x264_args

    def _build_af(clip_dur: float) -> str:
        loud = f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"
        if not use_loop:
            return loud
        if clip_dur > 0.3:
            fade_out_st = max(0.0, clip_dur - fade_s)
            return f"afade=t=in:st=0:d={fade_s:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_s:.3f},{loud}"
        return f"afade=t=in:st=0:d={fade_s:.3f},{loud}"

    def _build_standard_cmd(codec_args: list[str]) -> list[str]:
        c = ["ffmpeg", "-y"]
        if trim_start > 0:
            c += ["-ss", f"{trim_start:.3f}"]
        c += ["-i", str(raw_path)]
        dur = 0.0
        if trim_end > trim_start > 0 or trim_end > 0:
            dur = max(1.0, trim_end - trim_start)
            c += ["-t", f"{dur:.3f}"]
        if not has_audio:
            c += ["-f", "lavfi", "-t", f"{max(1.0, dur):.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
        a_map = "0:a:0" if has_audio else "1:a:0"
        c += [
            "-filter_complex",
            vf_complex,
            "-map",
            "[vout]",
            "-map",
            a_map,
            "-af",
            _build_af(dur),
            "-shortest",
            "-r",
            str(int(r_cfg.get("fps", 30))),
            *codec_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        return c

    def _build_teaser_cmd(codec_args: list[str]) -> list[str] | None:
        if not (use_teaser and has_audio):
            return None
        if t_abs_end - t_abs_start < 0.4:
            return None
        af_chain = _build_af(out_dur)
        vf_body = vf_complex.replace("[0:v]", "[vcat]", 1)
        if move_cut:
            # Move mode: teaser window first, then the clip with that window cut out.
            vf_teaser = (
                f"[0:v]split=3[vta][vba][vbb];"
                f"[vta]trim=start={t_abs_start:.3f}:end={t_abs_end:.3f},setpts=PTS-STARTPTS[v0];"
                f"[vba]trim=start={float(trim_start):.3f}:end={t_abs_start:.3f},setpts=PTS-STARTPTS[v1];"
                f"[vbb]trim=start={t_abs_end:.3f}:end={float(trim_end):.3f},setpts=PTS-STARTPTS[v2];"
                f"[v0][v1][v2]concat=n=3:v=1:a=0[vcat];"
                f"[0:a:0]asplit=3[ata][aba][abb];"
                f"[ata]atrim=start={t_abs_start:.3f}:end={t_abs_end:.3f},asetpts=PTS-STARTPTS[a0];"
                f"[aba]atrim=start={float(trim_start):.3f}:end={t_abs_start:.3f},asetpts=PTS-STARTPTS[a1];"
                f"[abb]atrim=start={t_abs_end:.3f}:end={float(trim_end):.3f},asetpts=PTS-STARTPTS[a2];"
                f"[a0][a1][a2]concat=n=3:v=0:a=1[acat];"
                f"{vf_body};"
                f"[acat]{af_chain}[aout]"
            )
        else:
            # Duplicate mode: flash the window first, then play the full clip.
            vf_teaser = (
                f"[0:v]split=2[vt_in][vm_in];"
                f"[vt_in]trim=start={t_abs_start:.3f}:end={t_abs_end:.3f},setpts=PTS-STARTPTS[vt];"
                f"[vm_in]trim=start={float(trim_start):.3f}:end={float(trim_end):.3f},setpts=PTS-STARTPTS[vm];"
                f"[0:a:0]asplit=2[at_in][am_in];"
                f"[at_in]atrim=start={t_abs_start:.3f}:end={t_abs_end:.3f},asetpts=PTS-STARTPTS[at];"
                f"[am_in]atrim=start={float(trim_start):.3f}:end={float(trim_end):.3f},asetpts=PTS-STARTPTS[am];"
                f"[vt][at][vm][am]concat=n=2:v=1:a=1[vcat][acat];"
                f"{vf_body};"
                f"[acat]{af_chain}[aout]"
            )
        return [
            "ffmpeg", "-y",
            "-i", str(raw_path),
            "-filter_complex", vf_teaser,
            "-map", "[vout]",
            "-map", "[aout]",
            "-shortest",
            "-r", str(int(r_cfg.get("fps", 30))),
            *codec_args,
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            str(out_path),
        ]

    teaser_cmd = _build_teaser_cmd(vcodec)
    cmd = teaser_cmd if teaser_cmd is not None else _build_standard_cmd(vcodec)

    logger.info("Rendering clip %s (%s, look=%s)...", clip_id, "NVENC" if use_nvenc else "x264", look["id"])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 and use_nvenc:
        logger.warning("NVENC failed, falling back to libx264: %s", res.stderr[-300:])
        cmd_cpu = _build_teaser_cmd(x264_args) if teaser_cmd is not None else _build_standard_cmd(x264_args)
        if cmd_cpu is not None:
            res = subprocess.run(cmd_cpu, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 and teaser_cmd is not None:
        logger.warning("Teaser render failed, retrying standard render: %s", res.stderr[-250:])
        write_ass_subtitles(
            captions=captions,
            ass_path=ass_path,
            look=look,
            trim_start=trim_start,
            handle=s_cfg.get("handle", ""),
            game_name=s_cfg.get("game_name", "GTA 6"),
            game_tag_seconds=float(r_cfg.get("game_tag_seconds", 2.0)),
            censor=bool(r_cfg.get("censor_swear_words", True)),
            hook_text=hook_text if use_hook else "",
            hook_seconds=hook_sec,
        )
        res = subprocess.run(_build_standard_cmd(x264_args), capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg render failed: {res.stderr[-500:]}")

    return out_path, look["id"]
