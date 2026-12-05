"""Deterministic climax detection and teaser planning for Shorts cold opens.

The teaser is the "scroll stopper": the strongest beat of a clip is moved to
0:00, so a viewer sees the payoff before they can decide to swipe away.
Detection is local (audio RMS + word burst), deterministic, and needs no API.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("clipper")

SAMPLE_RATE = 16000
HOP_SECONDS = 0.25
MIN_MARGIN = 1.2


def _decode_pcm(raw_path: Path, start: float, duration: float) -> np.ndarray | None:
    """Decode one audio window to mono float32 samples, or None when unreadable."""
    duration = float(duration)
    if duration <= 0.2:
        return None
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-ss", f"{max(0.0, float(start)):.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(raw_path),
        "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=180)
    except Exception as exc:
        logger.debug("Teaser audio decode failed for %s: %s", raw_path, exc)
        return None
    if res.returncode != 0 or not res.stdout:
        return None
    samples = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size < SAMPLE_RATE // 2:
        return None
    return samples


def _rms_frames(samples: np.ndarray) -> np.ndarray:
    """Root-mean-square loudness per HOP_SECONDS frame."""
    frame = int(SAMPLE_RATE * HOP_SECONDS)
    frames = samples.size // frame
    if frames <= 0:
        return np.zeros(0, dtype=np.float32)
    trimmed = samples[: frames * frame].reshape(frames, frame)
    return np.sqrt(np.mean(np.square(trimmed), axis=1)).astype(np.float32)


def _word_spans(
    captions: list[dict[str, Any]] | None, trim_start: float, duration: float
) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for item in captions or []:
        try:
            start = float(item.get("start", 0)) - float(trim_start)
            end = float(item.get("end", 0)) - float(trim_start)
        except (TypeError, ValueError):
            continue
        if end <= 0.0 or start >= duration:
            continue
        spans.append((max(0.0, start), min(duration, end)))
    spans.sort()
    return spans


def _burst(spans: list[tuple[float, float]], start: float, end: float) -> int:
    return sum(1 for s, e in spans if s < end and e > start)


def detect_climax(
    raw_path: Path,
    captions: list[dict[str, Any]] | None,
    trim_start: float,
    trim_end: float,
    teaser_duration: float = 2.5,
) -> dict[str, Any] | None:
    """Return the strongest teaser window relative to trim_start, or None."""
    trim_start = float(trim_start)
    trim_end = float(trim_end)
    duration = trim_end - trim_start
    if duration < 4.0:
        return None

    want = max(1.2, min(3.0, float(teaser_duration)))
    want = min(want, duration - 2.4)
    if want < 1.2:
        return None

    samples = _decode_pcm(raw_path, trim_start, duration)
    if samples is None:
        return None
    rms = _rms_frames(samples)
    if rms.size < 4:
        return None

    spans = _word_spans(captions, trim_start, duration)
    latest = duration - want - MIN_MARGIN
    if latest <= MIN_MARGIN:
        return None

    starts: list[float] = []
    loud: list[float] = []
    burst: list[float] = []
    step = HOP_SECONDS
    cursor = MIN_MARGIN
    win_frames = max(1, int(round(want / HOP_SECONDS)))
    while cursor <= latest + 1e-6:
        i0 = int(round(cursor / HOP_SECONDS))
        i1 = min(rms.size, i0 + win_frames)
        if i1 > i0:
            starts.append(cursor)
            loud.append(float(np.mean(rms[i0:i1])))
            burst.append(float(_burst(spans, cursor, cursor + want)))
        cursor += step
    if len(starts) < 2:
        return None

    loud_arr = np.asarray(loud, dtype=np.float32)
    burst_arr = np.asarray(burst, dtype=np.float32)
    lo = float(np.percentile(loud_arr, 10))
    hi = float(np.percentile(loud_arr, 95))
    loud_norm = np.clip((loud_arr - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    burst_norm = burst_arr / max(1.0, float(burst_arr.max()))
    combined = 0.65 * loud_norm + 0.35 * burst_norm

    idx = int(np.argmax(combined))
    best_start = float(starts[idx])
    spread = float(np.std(combined))
    confidence = 0.0
    if spread > 1e-6:
        confidence = max(0.0, min(1.0, ((float(combined[idx]) - float(np.mean(combined))) / spread) / 2.5))

    cut_start = best_start
    cut_end = best_start + want

    # Snap to spoken-word boundaries so no word is cut in half.
    if spans:
        anchors = [span for span in spans if abs(span[0] - best_start) <= 0.45]
        if anchors:
            anchor = min(anchors, key=lambda span: abs(span[0] - best_start))
            cut_start = max(MIN_MARGIN, anchor[0] - 0.06)
        target = cut_start + want
        ends = [span[1] for span in spans if abs(span[1] - target) <= 0.55]
        if ends:
            chosen = min(ends, key=lambda value: abs(value - target))
            cut_end = max(cut_start + 1.0, min(duration - MIN_MARGIN, chosen + 0.08))
        else:
            cut_end = min(duration - MIN_MARGIN, cut_start + want)
    else:
        cut_end = min(duration - MIN_MARGIN, cut_end)

    if cut_end - cut_start < 1.0:
        return None

    return {
        "start": round(cut_start, 2),
        "end": round(cut_end, 2),
        "duration": round(cut_end - cut_start, 2),
        "confidence": round(confidence, 3),
        "source": "audio",
    }


def plan_teaser(
    raw_path: Path,
    captions: list[dict[str, Any]] | None,
    trim_start: float,
    trim_end: float,
    cfg: dict[str, Any],
    force: bool = False,
    mode: str | None = None,
    start: float | None = None,
    end: float | None = None,
) -> dict[str, Any] | None:
    """Decide whether a clip gets a teaser and which window/mode to use."""
    r_cfg = (cfg or {}).get("render", {}) or {}
    trim_start = float(trim_start or 0.0)
    trim_end = float(trim_end or 0.0)
    body = trim_end - trim_start
    if body < 2.0:
        return None

    if not force and not bool(r_cfg.get("teaser_auto_enabled", True)):
        return None
    if not force and body < float(r_cfg.get("teaser_min_clip_seconds", 20.0)):
        return None

    want_mode = str(mode or r_cfg.get("teaser_mode", "move") or "move").lower()
    if want_mode not in ("move", "duplicate"):
        want_mode = "move"

    teaser_dur = max(1.2, min(3.0, float(r_cfg.get("teaser_duration_seconds", 2.5))))
    info: dict[str, Any] | None = None

    if start is not None and end is not None:
        try:
            manual_start = max(0.0, float(start))
            manual_end = min(body, float(end))
        except (TypeError, ValueError):
            manual_start = manual_end = 0.0
        if manual_end - manual_start >= 1.0:
            info = {
                "start": round(manual_start, 2),
                "end": round(manual_end, 2),
                "duration": round(manual_end - manual_start, 2),
                "confidence": 1.0,
                "source": "manual",
            }

    if info is None:
        info = detect_climax(raw_path, captions, trim_start, trim_end, teaser_dur)

    if info is None:
        if not force:
            return None
        fallback = max(1.2, min(body - teaser_dur - 1.2, body * 0.7))
        info = {
            "start": round(fallback, 2),
            "end": round(fallback + teaser_dur, 2),
            "duration": teaser_dur,
            "confidence": 0.0,
            "source": "fallback",
        }

    min_conf = float(r_cfg.get("teaser_min_confidence", 0.12))
    if not force and info["source"] == "audio" and float(info["confidence"]) < min_conf:
        return None

    info["mode"] = want_mode
    if want_mode == "move" and (
        float(info["start"]) < 1.2 or float(info["end"]) > body - 1.2
    ):
        # Moving a scene that sits on a clip edge would break the hook or the
        # seamless loop, so keep the payoff and duplicate it instead.
        info["mode"] = "duplicate"
    return info