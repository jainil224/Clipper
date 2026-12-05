"""Viral cover image generator for Shorts (3 designed styles per clip).

Covers are built from a frame of the rendered Short (gameplay on top, facecam
panel below).  Every style gets a cinematic grade, a polished gamer
face-reaction card and a bold caption placed in the emptiest part of the
gameplay so it never sits on the face or the key action.
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from .config import CLIPS_DIR, ensure_dirs, load_config
from .remember import probe_duration

logger = logging.getLogger("clipper")

_W, _H = 1080, 1920
_ACCENT_HEX = "#b8ff3c"
_ACCENT_RGB = (184, 255, 60)
_HOT_HEX = "#ffbf40"
_INK_RGB = (9, 9, 11)
_PANEL_RGB = (17, 19, 24)

_FONT_ROOT = Path(__file__).resolve().parent.parent / "assets" / "fonts"

_FONT_STACKS: dict[str, list[str]] = {
    "display": [
        "Anton.ttf", "BebasNeue-Bold.ttf", "ArchivoBlack-Regular.ttf",
        "ariblk.ttf", "impact.ttf", "bahnschrift.ttf", "FRAMD.TTF", "seguibl.ttf",
    ],
    "display2": [
        "impact.ttf", "Anton.ttf", "ariblk.ttf", "AGENCYB.TTF", "bauhs93.ttf",
        "seguibl.ttf", "FRAMD.TTF",
    ],
    "label": [
        "bahnschrift.ttf", "seguibl.ttf", "FRAMD.TTF", "ariblk.ttf", "arialbd.ttf",
    ],
}

_bundled_cache: dict[str, Path] | None = None
_font_overrides: dict[str, Path] = {}
_MEASURE = ImageDraw.Draw(Image.new("L", (8, 8)))


# ---------------------------------------------------------------- fonts
def _bundled_fonts() -> dict[str, Path]:
    found: dict[str, Path] = {}
    if _FONT_ROOT.exists():
        for p in _FONT_ROOT.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".ttf", ".otf", ".ttc"):
                found.setdefault(p.name.lower(), p)
    return found


def _set_font_overrides(primary: Any, secondary: Any) -> None:
    _font_overrides.clear()
    for role, name in (("display", primary), ("display2", secondary)):
        raw = str(name or "").strip()
        if not raw:
            continue
        path = Path(raw)
        if not path.is_absolute():
            path = _FONT_ROOT / raw
        if path.exists():
            _font_overrides[role] = path
        else:
            logger.warning("Cover font override not found, ignoring: %s", raw)


def _resolve_font(size: int, style: str = "display") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    global _bundled_cache
    size = max(6, int(size))
    override = _font_overrides.get(style)
    if override is not None:
        try:
            return ImageFont.truetype(str(override), size=size)
        except Exception:
            pass
    if _bundled_cache is None:
        _bundled_cache = _bundled_fonts()
    for name in _FONT_STACKS.get(style, _FONT_STACKS["display"]):
        path = _bundled_cache.get(name.lower())
        if path is None:
            candidate = Path("C:/Windows/Fonts") / name
            path = candidate if candidate.exists() else None
        if path is None:
            continue
        try:
            return ImageFont.truetype(str(path), size=size)
        except Exception:
            continue
    for path in _bundled_cache.values():
        try:
            return ImageFont.truetype(str(path), size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _text_w(font: Any, text: str) -> float:
    try:
        return _MEASURE.textlength(text, font=font)
    except Exception:
        return len(text) * 10.0


# ---------------------------------------------------------------- text helpers
def _clean_hook_text(*sources: Any, fallback: str = "GTA 6 VIRAL CLIP", max_words: int = 6, max_chars: int = 46) -> str:
    for src in sources:
        txt = re.sub(r"#\S+", " ", str(src or ""))
        txt = re.sub(r"[^\x20-\x7E]", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        if not txt:
            continue
        txt = re.sub(r"^\s*(gta\s*6|gta\s*5|gta6|gta5)\s*[-:\u2013]?\s*", "", txt, flags=re.I)
        txt = txt.upper().strip(" -:&!,.")
        if not txt:
            continue
        words = txt.split()[:max_words]
        out = " ".join(words)
        if len(out) > max_chars:
            out = out[:max_chars].rsplit(" ", 1)[0]
        out = out.strip(" -:&!,.")
        if out:
            return out
    return fallback


def _highlight_words(text: str) -> list[str]:
    words = [w.strip(".,!?:;\"'") for w in re.split(r"\s+", text or "") if len(w) > 3]
    words.sort(key=len, reverse=True)
    return words[:2]


def _wrap(text: str, font: Any, max_w: float, max_lines: int) -> list[str]:
    words = (text or "").split()
    if not words:
        return []
    lines: list[str] = []
    cur = ""
    for word in words:
        trial = (cur + " " + word).strip()
        if _text_w(font, trial) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    out = []
    for line in lines[:max_lines]:
        while _text_w(font, line) > max_w and len(line) > 1:
            line = line[:-1]
        if line:
            out.append(line)
    return out


def _fit_caption(text: str, max_w: float, max_lines: int, prefer: int, minimum: int, style: str = "display"):
    size = int(prefer)
    while size >= int(minimum):
        font = _resolve_font(size, style)
        lines = _wrap(text, font, max_w, max_lines)
        if lines and all(_text_w(font, line) <= max_w for line in lines):
            return size, lines, font
        size -= 4
    size = max(10, int(minimum))
    font = _resolve_font(size, style)
    return size, _wrap(text, font, max_w, max_lines), font


# ---------------------------------------------------------------- image ops
def _lut(fn: Any) -> list[int]:
    return [max(0, min(255, int(fn(i)))) for i in range(256)]


def _split_tone(img: Image.Image, strength: float = 0.16) -> Image.Image:
    r, g, b = img.split()
    k = max(0.0, min(1.0, strength))
    r_lut = _lut(lambda v: v + k * (v / 255.0) * 24 - k * ((255 - v) / 255.0) * 16)
    g_lut = _lut(lambda v: v + k * (v / 255.0) * 4)
    b_lut = _lut(lambda v: v + k * ((255 - v) / 255.0) * 26 - k * (v / 255.0) * 12)
    return Image.merge("RGB", (r.point(r_lut), g.point(g_lut), b.point(b_lut)))


def _vignette(img: Image.Image, strength: float = 0.5) -> Image.Image:
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse([w * 0.04, h * 0.01, w * 0.96, h * 0.99], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(w, h) * 0.09))
    dark = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dark.putalpha(mask.point(lambda v: int((255 - v) * max(0.0, min(1.0, strength)))))
    return Image.alpha_composite(img.convert("RGBA"), dark).convert("RGB")


def _bloom(img: Image.Image, amount: float = 0.16, radius: float = 8) -> Image.Image:
    blur = img.filter(ImageFilter.GaussianBlur(radius))
    screened = ImageChops.screen(img, blur)
    return Image.blend(img, screened, max(0.0, min(1.0, amount)))


def _cinematic_grade(img: Image.Image) -> Image.Image:
    img = ImageOps.autocontrast(img.convert("RGB"), cutoff=1)
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = ImageEnhance.Color(img).enhance(1.22)
    img = ImageEnhance.Sharpness(img).enhance(1.12)
    img = _split_tone(img, 0.16)
    img = _bloom(img, 0.16, 8)
    img = _vignette(img, 0.5)
    return img


def _panel_darken(img: Image.Image, game_h: int, alpha: int = 235) -> Image.Image:
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    ramp = max(1, int((h - game_h) * 0.25))
    start = max(0, game_h - 60)
    for y in range(start, h):
        if y < game_h:
            t = (y - start) / 60.0
            a = int(alpha * 0.5 * t)
        else:
            t = min(1.0, (y - game_h) / ramp)
            a = int(alpha * (0.55 + 0.45 * t))
        d.line([(0, y), (w, y)], fill=(6, 8, 12, a))
    return Image.alpha_composite(img.convert("RGBA"), overlay)


def _band_scrim(img: Image.Image, y0: int, y1: int, alpha: int) -> Image.Image:
    w, h = img.size
    y0, y1 = max(0, min(h, int(y0))), max(0, min(h, int(y1)))
    if y1 <= y0:
        return img
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    span = y1 - y0
    for i in range(span):
        t = i / max(1, span - 1)
        a = int(alpha * (1.0 - abs(2.0 * t - 1.0)) ** 0.8)
        d.line([(0, y0 + i), (w, y0 + i)], fill=(6, 8, 12, a))
    return Image.alpha_composite(img.convert("RGBA"), overlay)


def _top_gradient(img: Image.Image, alpha: int = 120, height: int = 460) -> Image.Image:
    w, h = img.size
    height = min(height, h)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for y in range(height):
        a = int(alpha * (1 - y / height) ** 1.4)
        d.line([(0, y), (w, y)], fill=(6, 8, 12, a))
    return Image.alpha_composite(img.convert("RGBA"), overlay)


def _round_mask(w: int, h: int, radius: int, scale: int = 4) -> Image.Image:
    m = Image.new("L", (w * scale, h * scale), 0)
    ImageDraw.Draw(m).rounded_rectangle(
        [0, 0, w * scale - 1, h * scale - 1], radius=max(0, int(radius)) * scale, fill=255
    )
    return m.resize((w, h), Image.Resampling.LANCZOS)


def _circle_mask(size: int, scale: int = 4) -> Image.Image:
    m = Image.new("L", (size * scale, size * scale), 0)
    ImageDraw.Draw(m).ellipse([0, 0, size * scale - 1, size * scale - 1], fill=255)
    return m.resize((size, size), Image.Resampling.LANCZOS)


def _detail(pil: Image.Image, box: tuple[int, int, int, int]) -> float:
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(pil.width, x1), min(pil.height, y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    region = pil.crop((x0, y0, x1, y1)).convert("L")
    region = region.resize((max(1, region.width // 5), max(1, region.height // 5)), Image.BILINEAR)
    hist = region.filter(ImageFilter.FIND_EDGES).histogram()
    total = sum(hist) or 1
    return sum(i * c for i, c in enumerate(hist)) / total


def _choose_band(frame: Image.Image, y_min: int, y_max: int, band_h: int, avoid=None) -> int:
    best_score = None
    best_y = y_min
    step = max(80, band_h // 2)
    y = y_min
    while y + band_h <= y_max:
        box = (0, y, frame.width, y + band_h)
        score = _detail(frame, box)
        if avoid:
            ax0, ay0, ax1, ay1 = avoid
            overlap = max(0, min(box[2], ax1) - max(box[0], ax0)) * max(0, min(box[3], ay1) - max(box[1], ay0))
            if overlap > 0:
                score += 6000.0 * (overlap / max(1, band_h * frame.width))
        if best_score is None or score < best_score:
            best_score, best_y = score, y
        y += step
    return best_y


# ---------------------------------------------------------------- face card
def _crop_face(panel: Image.Image, cw: int, ch: int, bias_y: float = 0.5) -> Image.Image:
    pw, ph = panel.size
    cw = max(1, min(cw, pw))
    ch = max(1, min(ch, ph))
    left = (pw - cw) // 2
    top = int((ph - ch) * max(0.0, min(1.0, bias_y)))
    return panel.crop((left, top, left + cw, top + ch))


def _polish_face(card: Image.Image) -> Image.Image:
    card = ImageEnhance.Contrast(card).enhance(1.10)
    card = ImageEnhance.Color(card).enhance(1.18)
    card = ImageEnhance.Brightness(card).enhance(1.04)
    return card.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=2))


def _face_card(panel: Image.Image, cw: int, ch: int, *, circle: bool = False,
               border=_ACCENT_RGB, border_w: int = 8, glow: int = 120,
               angle: float = 0.0, bias_y: float = 0.5) -> Image.Image:
    card = _polish_face(_crop_face(panel, cw, ch, bias_y))
    if circle:
        side = min(cw, ch)
        card = card.resize((side, side), Image.Resampling.LANCZOS)
        mask = _circle_mask(side)
    else:
        mask = _round_mask(cw, ch, radius=int(min(cw, ch) * 0.12))
    rgba = card.convert("RGBA")
    rgba.putalpha(mask)
    w, h = rgba.size
    pad = border_w * 3
    canvas = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    box_glow = [pad - border_w, pad - border_w, pad + w + border_w, pad + h + border_w]
    box_line = [pad - border_w // 2, pad - border_w // 2, pad + w + border_w // 2, pad + h + border_w // 2]
    glow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    if circle:
        gd.ellipse(box_glow, outline=border + (glow,), width=border_w * 2)
    else:
        gd.rounded_rectangle(box_glow, radius=int(min(w, h) * 0.12) + border_w, outline=border + (glow,), width=border_w * 2)
    canvas = Image.alpha_composite(canvas, glow_layer.filter(ImageFilter.GaussianBlur(border_w * 1.4)))
    bd = ImageDraw.Draw(canvas)
    if circle:
        bd.ellipse(box_line, outline=border, width=max(2, border_w))
    else:
        bd.rounded_rectangle(box_line, radius=int(min(w, h) * 0.12), outline=border, width=max(2, border_w))
    canvas.alpha_composite(rgba, (pad, pad))
    if angle:
        canvas = canvas.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    return canvas


def _place(base: Image.Image, overlay: Image.Image, x: int, y: int) -> Image.Image:
    x = max(0, min(base.width - overlay.width, int(x)))
    y = max(0, min(base.height - overlay.height, int(y)))
    base.alpha_composite(overlay, (x, y))
    return base


# ---------------------------------------------------------------- vector + text
def _vector(base: Image.Image, draw_fn, scale: int = 2) -> Image.Image:
    layer = Image.new("RGBA", (base.width * scale, base.height * scale), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer), scale)
    layer = layer.resize(base.size, Image.Resampling.LANCZOS)
    return Image.alpha_composite(base, layer)


def _draw_bar(d: ImageDraw.ImageDraw, scale: int, x0: float, y: float, width: float, height: int = 10, color: str = _ACCENT_HEX) -> None:
    d.rounded_rectangle(
        [int(x0 * scale), int(y * scale), int((x0 + width) * scale), int((y + height) * scale)],
        radius=int(height * scale / 2), fill=color,
    )


def _draw_caption(d: ImageDraw.ImageDraw, scale: int, lines: list[str], size: int,
                  center_x: float, top_y: float, *, fill: str, highlight_words: list[str],
                  highlight_color: str, stroke_width: int, stroke_fill: str, gap: int,
                  style: str = "display") -> float:
    font = _resolve_font(int(size * scale), style)
    marks = {w.strip(".,!?:;\"'").lower() for w in highlight_words if len(w) > 2}
    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    y = int(top_y * scale)
    space = d.textlength(" ", font=font)
    for line in lines:
        words = line.split()
        widths = [d.textlength(word, font=font) for word in words]
        total = sum(widths) + space * max(0, len(words) - 1)
        x = int(center_x * scale - total / 2)
        for word, ww in zip(words, widths):
            color = highlight_color if word.strip(".,!?:;\"'").lower() in marks else fill
            d.text((x, y), word, font=font, fill=color,
                   stroke_width=int(stroke_width * scale), stroke_fill=stroke_fill)
            x += ww + space
        y += line_h + int(gap * scale)
    return y / scale


def _badge_spec(score: int, ccfg: dict[str, Any]):
    style = str(ccfg.get("score_badge_style", "tiered") or "tiered").lower()
    if style == "off":
        return None
    s = int(score or 0)
    if s <= 0:
        return None
    if style == "plain":
        return f"{s}/10", _HOT_HEX, _HOT_HEX
    viral_min = int(ccfg.get("viral_badge_min_score", 8) or 8)
    if s >= viral_min:
        return f"VIRAL {s}/10", _ACCENT_HEX, _ACCENT_HEX
    if s == 7:
        return f"HOT {s}/10", _HOT_HEX, _HOT_HEX
    return None


def _draw_badge(d: ImageDraw.ImageDraw, scale: int, spec, *, anchor: str = "tl", margin: int = 64, top: int = 110) -> None:
    text, fill, outline = spec
    font = _resolve_font(int(40 * scale), "label")
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = int(26 * scale), int(15 * scale)
    w, h = int(tw + pad_x * 2), int(th + pad_y * 2)
    x = int((_W - margin) * scale) - w if anchor == "tr" else int(margin * scale)
    y = int(top * scale)
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=_INK_RGB + (235,), outline=outline, width=int(3 * scale))
    d.text((x + pad_x - bbox[0], y + pad_y - bbox[1]), text, font=font, fill=fill)


# ---------------------------------------------------------------- frame io
def _extract_frame(video_path: Path, ts: float, out_png: Path) -> bool:
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{max(0.0, ts):.3f}", "-i", str(video_path),
             "-frames:v", "1", "-pix_fmt", "rgb24", str(out_png)],
            capture_output=True, timeout=25,
        )
        return res.returncode == 0 and out_png.exists() and out_png.stat().st_size > 0
    except Exception as exc:
        logger.warning("Cover frame extract failed at %.2fs: %s", ts, exc)
        return False


def _fit_vertical(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    sw, sh = rgb.size
    if sw == _W and sh == _H:
        return rgb
    scale = max(_W / max(1, sw), _H / max(1, sh))
    nw, nh = int(round(sw * scale)), int(round(sh * scale))
    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
    left = max(0, (nw - _W) // 2)
    top = max(0, (nh - _H) // 2)
    return resized.crop((left, top, left + _W, top + _H))


def _save(img: Image.Image, out_path: Path, quality: int) -> None:
    img = img.convert("RGB")
    q = max(60, min(98, int(quality)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in (q, q - 8, 84):
        img.save(out_path, "JPEG", quality=attempt, optimize=True, subsampling=0, progressive=True)
        if out_path.stat().st_size <= 2_000_000:
            return
    img.save(out_path, "JPEG", quality=84, optimize=True, progressive=True)


# ---------------------------------------------------------------- renderers
def _render_style(frame: Image.Image, style_id: int, hook: str, category: str, score: int,
                  panel_h: int, ccfg: dict[str, Any], out_path: Path, quality: int) -> None:
    frame = frame.convert("RGB")
    stacked = frame.size == (_W, _H)
    game_h = (_H - panel_h) if stacked else _H
    game_h = max(420, min(_H - 260, int(game_h)))

    base = _cinematic_grade(frame)
    if style_id == 3:
        inset = 0.06
        base = base.crop(
            (int(_W * inset), int(_H * inset), int(_W * (1 - inset)), int(_H * (1 - inset)))
        ).resize((_W, _H), Image.Resampling.LANCZOS)
    base = base.convert("RGBA")

    face_panel = base.crop((0, game_h, _W, _H)).convert("RGB") if stacked else None
    highlight = _highlight_words(hook)
    badge = _badge_spec(score, ccfg)

    card_img = None
    card_box = None
    # Styles 1 and 3 float a hero face card over a dark bed. Style 2 keeps the
    # real facecam panel visible (no duplicated face) and acts as the clean option.
    if face_panel is not None and ccfg.get("face_card", True) and style_id in (1, 3):
        if style_id == 1:
            card_img = _face_card(face_panel, 600, 700, angle=-4.0)
            card_box = (_W - card_img.width - 56, _H - card_img.height - 70,
                        _W - 56, _H - 70)
        else:
            card_img = _face_card(face_panel, 640, 740, angle=5.0)
            card_box = (56, _H - card_img.height - 70, 56 + card_img.width, _H - 70)

    if stacked and style_id in (1, 3):
        base = _panel_darken(base, game_h, 225)

    pref_band = str(ccfg.get("caption_band", "auto") or "auto").lower()
    band_h = 430
    if style_id == 1:
        if pref_band == "top":
            band_y = 140
        elif pref_band == "middle":
            band_y = max(140, (game_h - band_h) // 2)
        elif pref_band == "bottom":
            band_y = max(140, game_h - band_h - 40)
        else:
            band_y = _choose_band(base.convert("RGB"), 140, max(160, game_h - 80), band_h, avoid=card_box)
        base = _band_scrim(base, band_y - 40, band_y + band_h, 170)
        caption_top = band_y + 30
        fill, hl_color, stroke_fill = "#ffffff", _ACCENT_HEX, "#09090b"
        bar_pos = "under"
        prefer = 88
    elif style_id == 2:
        band_y = max(180, game_h - band_h - 40)
        base = _band_scrim(base, band_y - 30, band_y + band_h + 30, 190)
        caption_top = band_y + 40
        fill, hl_color, stroke_fill = "#ffffff", _ACCENT_HEX, "#09090b"
        bar_pos = "above"
        prefer = 78
    else:
        band_y = 300
        base = _band_scrim(base, band_y - 40, band_y + band_h, 160)
        caption_top = band_y + 30
        fill, hl_color, stroke_fill = _ACCENT_HEX, "#ffffff", "#09090b"
        bar_pos = "none"
        prefer = 90

    base = _top_gradient(base, 115, 460)
    if card_img is not None and card_box is not None:
        base = _place(base, card_img, card_box[0], card_box[1])

    max_w = int(_W * 0.84)
    size, lines, _ = _fit_caption(hook, max_w, 3, prefer, 46, "display")
    block_h = int(size * 1.12) * max(1, len(lines))
    top_y = caption_top + max(0, (band_h - block_h) // 2)
    center_x = _W // 2

    def draw(d: ImageDraw.ImageDraw, scale: int) -> None:
        if stacked and style_id == 2:
            d.rectangle([0, int((game_h - 3) * scale), int(_W * scale), int((game_h + 3) * scale)], fill=_ACCENT_HEX)
        if bar_pos == "above":
            _draw_bar(d, scale, _W * 0.5 - 120, top_y - 20, 240, 10)
        elif bar_pos == "under":
            _draw_bar(d, scale, _W * 0.5 - 110, top_y + block_h + 16, 220, 10)
        _draw_caption(d, scale, lines, size, center_x, top_y,
                      fill=fill, highlight_words=highlight, highlight_color=hl_color,
                      stroke_width=9, stroke_fill=stroke_fill, gap=12)
        if badge:
            _draw_badge(d, scale, badge, anchor="tr" if style_id in (2, 3) else "tl")

    img = _vector(base, draw, scale=2)
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=110, threshold=3))
    _save(img, out_path, quality)


# ---------------------------------------------------------------- public API
def prepare_thumbnail(path: Path) -> Path:
    """Return a YouTube-safe JPEG thumbnail under 2 MB, re-encoding only if needed."""
    src = Path(str(path or ""))
    if not src.exists():
        raise FileNotFoundError(f"Cover image not found: {src}")
    if src.suffix.lower() in (".jpg", ".jpeg") and src.stat().st_size <= 2_000_000:
        return src
    out = src.with_name(f"{src.stem}_yt.jpg")
    try:
        with Image.open(src) as raw:
            im = raw.convert("RGB")
            for quality in (95, 88, 80, 72):
                im.save(out, "JPEG", quality=quality, optimize=True, subsampling=0)
                if out.stat().st_size <= 2_000_000:
                    return out
    except Exception as exc:
        raise ValueError(f"Could not prepare the cover image: {exc}") from exc
    if out.exists() and out.stat().st_size <= 2_000_000:
        return out
    raise ValueError("Cover image is larger than YouTube's 2 MB thumbnail limit.")


def generate_cover_options(clip: dict[str, Any], cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Generate 3 designed covers (face reaction + cinematic grade + caption) for a clip."""
    ensure_dirs()
    clip_id = str(clip.get("id") or "")
    if not clip_id:
        raise ValueError("Clip ID is required.")

    if cfg is None:
        try:
            cfg = load_config()
        except Exception:
            cfg = {}
    cfg = cfg if isinstance(cfg, dict) else {}
    ccfg = dict(cfg.get("covers") or {})
    render_cfg = cfg.get("render") or {}
    panel_h = int(render_cfg.get("facecam_panel_height", 840) or 840)
    quality = int(ccfg.get("quality", 95) or 95)
    _set_font_overrides(ccfg.get("font_primary"), ccfg.get("font_secondary"))

    src_candidates = [Path(str(clip.get("output_path") or "")), Path(str(clip.get("raw_path") or ""))]
    video_path = next((p for p in src_candidates if str(p) and p.exists()), None)
    if video_path is None:
        raise FileNotFoundError("No rendered or raw video file found for this clip.")

    dur = probe_duration(video_path) or 20.0
    analysis = clip.get("analysis") or {}
    best_s = float(analysis.get("best_moment_seconds") or (dur * 0.5))
    timestamps = [
        max(0.4, min(dur - 0.4, dur * 0.18)),
        max(0.4, min(dur - 0.4, best_s)),
        max(0.4, min(dur - 0.4, dur * 0.80)),
    ]

    hook = _clean_hook_text(
        clip.get("hook_text"),
        clip.get("title"),
        fallback=str(clip.get("category_label") or "GTA 6 VIRAL CLIP"),
    )
    category = str(clip.get("category_label") or clip.get("category") or "GTA 6")
    score = int(clip.get("score") or 0)

    styles = [(1, "Reaction Frame"), (2, "Cinematic Banner"), (3, "Hook Punch")]
    covers: list[dict[str, Any]] = []
    for (idx, label), ts in zip(styles, timestamps):
        tmp_png = CLIPS_DIR / f"{clip_id}_cover_tmp_{idx}.png"
        out_jpg = CLIPS_DIR / f"{clip_id}_cover_{idx}.jpg"
        try:
            if _extract_frame(video_path, ts, tmp_png):
                with Image.open(tmp_png) as raw_im:
                    frame = _fit_vertical(raw_im)
                _render_style(frame, idx, hook, category, score, panel_h, ccfg, out_jpg, quality)
            else:
                _render_style(Image.new("RGB", (_W, _H), _PANEL_RGB), idx, hook, category, score, panel_h, ccfg, out_jpg, quality)
        except Exception as exc:
            logger.warning("Cover style %s failed for %s: %s", idx, clip_id, exc)
            try:
                _render_style(Image.new("RGB", (_W, _H), _PANEL_RGB), idx, hook, category, score, panel_h, ccfg, out_jpg, quality)
            except Exception:
                pass
        finally:
            try:
                tmp_png.unlink(missing_ok=True)
            except Exception:
                pass
        covers.append({
            "index": idx,
            "style": label,
            "filename": out_jpg.name,
            "path": str(out_jpg),
            "url": f"/media/{out_jpg.name}",
        })
    return covers