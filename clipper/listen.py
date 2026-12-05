"""Listen phase: faster-whisper word-level transcription & pause-snapped boundaries."""

from __future__ import annotations

import logging
import subprocess
import threading
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .config import MODELS_DIR, ensure_dirs

logger = logging.getLogger("clipper")

_MODEL_CACHE: dict[str, Any] = {}
_MODEL_LOCK = threading.Lock()
_TRANSCRIBE_LOCK = threading.Lock()


def _detect_device(cfg_device: str) -> tuple[str, str]:
    if cfg_device in ("cuda", "cpu"):
        return cfg_device, ("float16" if cfg_device == "cuda" else "int8")
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def get_whisper_model(cfg: dict[str, Any]):
    """Load and cache faster-whisper model inside D:\\auto clips\\models (thread-safe + CUDA OOM fallback)."""
    ensure_dirs()
    w_cfg = cfg.get("whisper", {})
    device, compute_type = _detect_device(w_cfg.get("device", "auto"))
    model_name = w_cfg.get("model") or ("large-v3" if device == "cuda" else "large-v3-turbo")
    if device == "cpu" and model_name == "large-v3":
        model_name = "large-v3-turbo"

    key = f"{model_name}:{device}:{compute_type}"
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        # Reuse an already-loaded fallback model if present
        for cached_key, cached_model in _MODEL_CACHE.items():
            if cached_key.startswith(f"{model_name}:") or (device == "cuda" and cached_key.endswith(":cpu:int8")):
                return cached_model

        from faster_whisper import WhisperModel  # type: ignore

        attempts: list[tuple[str, str, str]] = [(model_name, device, compute_type)]
        if device == "cuda":
            if compute_type != "int8_float16":
                attempts.append((model_name, "cuda", "int8_float16"))
            attempts.append(("large-v3-turbo" if model_name == "large-v3" else model_name, "cpu", "int8"))

        last_exc: Exception | None = None
        for m_name, dev, ctype in attempts:
            try:
                logger.info("Loading Whisper model '%s' on %s (%s)...", m_name, dev, ctype)
                model = WhisperModel(
                    m_name,
                    device=dev,
                    compute_type=ctype,
                    download_root=str(MODELS_DIR),
                )
                _MODEL_CACHE[key] = model
                _MODEL_CACHE[f"{m_name}:{dev}:{ctype}"] = model
                return model
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "out of memory" in msg or "cuda" in msg:
                    logger.warning("Whisper load on %s (%s) failed (%s); trying fallback...", dev, ctype, str(exc)[:120])
                    continue
                raise
        raise last_exc or RuntimeError("Failed to load Whisper model.")


def extract_mic_audio(video_path: Path, out_wav: Path) -> Path:
    """Extract mic-only Track 2 (0:a:1) when present, otherwise fallback to Track 1 (0:a:0)."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    audio_streams = [line.strip() for line in probe.stdout.splitlines() if line.strip()]
    stream_map = "0:a:1" if len(audio_streams) >= 2 else "0:a:0"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-map",
            stream_map,
            "-ac",
            "1",
            "-ar",
            "16000",
            str(out_wav),
        ],
        capture_output=True,
        timeout=60,
        check=True,
    )
    return out_wav


def snap_to_pause(words: list[dict[str, Any]], duration: float, min_pause: float = 0.25) -> tuple[float, float]:
    """Snap clip start and end to the nearest pause >= min_pause so no word is cut mid-word."""
    if not words:
        return 0.0, duration

    pauses: list[tuple[float, float]] = []
    if words[0]["start"] >= min_pause:
        pauses.append((0.0, words[0]["start"]))
    for i in range(len(words) - 1):
        gap = words[i + 1]["start"] - words[i]["end"]
        if gap >= min_pause:
            pauses.append((words[i]["end"], words[i + 1]["start"]))
    if duration - words[-1]["end"] >= min_pause:
        pauses.append((words[-1]["end"], duration))

    if not pauses:
        return max(0.0, words[0]["start"] - 0.1), min(duration, words[-1]["end"] + 0.1)

    start_cut = 0.0
    for p_start, p_end in pauses:
        if p_end <= 10.0:
            start_cut = (p_start + p_end) / 2.0
            break
    if start_cut == 0.0 and words[0]["start"] > min_pause:
        start_cut = max(0.0, words[0]["start"] - 0.15)

    end_cut = duration
    for p_start, p_end in reversed(pauses):
        if p_start >= max(start_cut + 5.0, duration - 10.0):
            end_cut = (p_start + p_end) / 2.0
            break

    if end_cut <= start_cut + 3.0:
        return 0.0, duration
    return round(start_cut, 2), round(end_cut, 2)


def _load_wav_float32(wav_path: Path) -> np.ndarray:
    """Load 16kHz mono PCM WAV as float32 numpy array (bypasses PyAV metadata_errors bug)."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_clip(video_path: Path, cfg: dict[str, Any], duration: float) -> dict[str, Any]:
    """Run Whisper on mic audio and return word timestamps + pause-snapped start/end."""
    wav_path = video_path.with_suffix(".mic.wav")
    extract_mic_audio(video_path, wav_path)
    model = get_whisper_model(cfg)
    audio = _load_wav_float32(wav_path)
    words: list[dict[str, Any]] = []
    with _TRANSCRIBE_LOCK:
        segments, _info = model.transcribe(audio, word_timestamps=True, vad_filter=True)
        for seg in segments:
            for w in getattr(seg, "words", []) or []:
                text = (w.word or "").strip()
                if text:
                    words.append({"word": text, "start": round(float(w.start), 3), "end": round(float(w.end), 3)})

    min_pause = float(cfg.get("whisper", {}).get("min_pause_seconds", 0.25))
    trim_start, trim_end = snap_to_pause(words, duration, min_pause=min_pause)
    return {
        "wav_path": str(wav_path),
        "words": words,
        "trim_start": trim_start,
        "trim_end": trim_end,
    }
