"""Face detection helper for the facecam crop editor (Task 7).

OpenCV 5 removed ``CascadeClassifier``, so the primary detector is the YuNet
DNN face model (``cv2.FaceDetectorYN``). The ~230 KB ONNX model is downloaded
once into ``models/`` and then reused offline. OpenCV 4 installs still use the
bundled Haar cascade. Every failure path returns ``None`` so the UI can fall
back to presets or manual dragging.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import urllib.request
from pathlib import Path
from typing import Any

from .config import MODELS_DIR, ensure_dirs

logger = logging.getLogger("clipper")

YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_PATH = MODELS_DIR / YUNET_MODEL_NAME
YUNET_MODEL_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx?raw=true",
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_MIN_BYTES = 100_000

_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOAD_TRIED = False
_DOWNLOAD_OK = False


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def download_model(force: bool = False) -> Path | None:
    """Fetch the YuNet face model once; cache the result for the whole process."""
    global _DOWNLOAD_TRIED, _DOWNLOAD_OK
    ensure_dirs()
    if YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size >= YUNET_MIN_BYTES and not force:
        return YUNET_MODEL_PATH
    if _DOWNLOAD_TRIED and not force:
        return YUNET_MODEL_PATH if _DOWNLOAD_OK else None

    with _DOWNLOAD_LOCK:
        if _DOWNLOAD_TRIED and not force:
            return YUNET_MODEL_PATH if _DOWNLOAD_OK else None
        _DOWNLOAD_TRIED = True
        _DOWNLOAD_OK = False
        for url in YUNET_MODEL_URLS:
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 GTA6Clipper/1.0"})
                with urllib.request.urlopen(request, timeout=45) as response:  # noqa: S310 - fixed URLs
                    data = response.read()
                if len(data) < YUNET_MIN_BYTES or data[:7] == b"version":
                    logger.info("Face model download rejected from %s (%d bytes).", url, len(data))
                    continue
                digest = hashlib.sha256(data).hexdigest()
                if digest != YUNET_SHA256:
                    logger.warning("Face model checksum mismatch from %s; refusing the download.", url)
                    continue
                YUNET_MODEL_PATH.write_bytes(data)
                _DOWNLOAD_OK = True
                logger.info("Face model ready: %s (%d bytes).", YUNET_MODEL_PATH, len(data))
                return YUNET_MODEL_PATH
            except Exception as exc:
                logger.info("Face model download failed from %s (%s).", url, exc)
        logger.warning("Auto face detection needs a one-time model download that failed; use a preset or drag manually.")
        return None


def _box_from_pixels(
    px: float,
    py: float,
    pw: float,
    ph: float,
    width: int,
    height: int,
    padding: float,
    faces: int,
) -> dict[str, Any]:
    """Expand a face rectangle by padding and convert it to clamped percentages."""
    pad_x = pw * padding
    pad_top = ph * (padding + 0.15)
    pad_bottom = ph * padding
    x1 = _clamp((px - pad_x) / width)
    y1 = _clamp((py - pad_top) / height)
    x2 = _clamp((px + pw + pad_x) / width)
    y2 = _clamp((py + ph + pad_bottom) / height)
    w = max(0.08, x2 - x1)
    h = max(0.08, y2 - y1)
    x = min(x1, 1.0 - w)
    y = min(y1, 1.0 - h)
    return {
        "x_pct": round(x, 4),
        "y_pct": round(y, 4),
        "w_pct": round(w, 4),
        "h_pct": round(h, 4),
        "faces": int(faces),
    }


def _detect_yunet(cv2: Any, image: Any, padding: float) -> dict[str, Any] | None:
    """Detect the largest face with the YuNet DNN model."""
    model_path = download_model()
    if not model_path:
        return None
    height, width = image.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(model_path), "", (width, height), 0.6, 0.3, 5000)
    detector.setInputSize((width, height))
    _, detections = detector.detect(image)
    if detections is None or len(detections) == 0:
        return None
    best = max(detections, key=lambda row: float(row[2]) * float(row[3]))
    return _box_from_pixels(
        float(best[0]), float(best[1]), float(best[2]), float(best[3]), width, height, padding, len(detections)
    )


def _detect_haar(cv2: Any, image: Any, padding: float) -> dict[str, Any] | None:
    """Detect the largest face with the legacy Haar cascade (OpenCV 4 only)."""
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.exists():
        return None
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        return None
    gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    height, width = gray.shape[:2]
    min_side = max(32, min(width, height) // 20)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    if len(faces) == 0:
        return None
    fx, fy, fw, fh = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    return _box_from_pixels(float(fx), float(fy), float(fw), float(fh), width, height, padding, len(faces))


def detect_face_box(image_path: Path, padding: float = 0.35) -> dict[str, Any] | None:
    """Find the largest face in a frame and return a padded crop box in percent.

    Returns ``{x_pct, y_pct, w_pct, h_pct, faces}`` or ``None`` when OpenCV is
    missing, the image cannot be read, or no face is found.
    """
    try:
        import cv2  # type: ignore
    except Exception as exc:
        logger.info("Face auto-detect unavailable (OpenCV import failed: %s).", exc)
        return None

    try:
        image = cv2.imread(str(image_path))
        if image is None:
            logger.info("Face auto-detect could not read %s.", image_path)
            return None
        if hasattr(cv2, "FaceDetectorYN"):
            box = _detect_yunet(cv2, image, padding)
            if box:
                return box
        if hasattr(cv2, "CascadeClassifier"):
            box = _detect_haar(cv2, image, padding)
            if box:
                return box
        return None
    except Exception as exc:
        logger.warning("Face detection failed: %s", exc)
        return None