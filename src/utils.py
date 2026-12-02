"""Shared web/back-end helpers: safe image decoding, size limits, in-memory image store, JSON errors."""
from __future__ import annotations

import base64
import io
import threading
import uuid
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_PIXELS = 40_000_000
MAX_UPLOAD_BYTES = 30 * 1024 * 1024


class ApiError(Exception):
    """An error that is safe to show to the user; becomes a JSON {"error": ...} response."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message, self.status = message, status


def decode_image(data: bytes) -> np.ndarray:
    """Bytes -> RGB uint8 array. Applies EXIF orientation (phone photos). Raises ApiError."""
    if not data:
        raise ApiError("The uploaded file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.width * img.height > MAX_PIXELS:
                raise ApiError(f"Image is too large ({img.width}x{img.height}). Maximum is {MAX_PIXELS // 1_000_000} megapixels.")
            img.load()
            img = ImageOps.exif_transpose(img)
            return np.array(img.convert("RGB"), dtype=np.uint8)
    except ApiError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise ApiError("The file could not be read as an image (it may be corrupted or not an image).")


def resize_max_side(image: np.ndarray, max_side: int) -> Tuple[np.ndarray, float]:
    """Downscale so the longest side <= max_side. Returns (image, scale <= 1)."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return image, 1.0
    s = max_side / longest
    return cv2.resize(image, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA), s


def to_data_url(image: np.ndarray, fmt: str = "png", quality: int = 90) -> str:
    """Encode a gray/RGB array as a base64 data URL for direct use in <img src>."""
    buf = io.BytesIO()
    pil = Image.fromarray(image)
    if fmt == "jpeg":
        pil.convert("RGB").save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        pil.save(buf, format="PNG", compress_level=3)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class ImageStore:
    """Thread-safe in-memory store (LRU) so sliders can re-process without re-uploading."""

    def __init__(self, max_items: int = 12):
        self._d: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self.max_items = max_items

    def put(self, image: np.ndarray, **meta) -> str:
        key = uuid.uuid4().hex[:12]
        with self._lock:
            self._d[key] = {"image": image, **meta}
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)
        return key

    def get(self, key: Optional[str]) -> Dict[str, Any]:
        with self._lock:
            if not key or key not in self._d:
                raise ApiError("Image not found or expired. Please upload it again.", 404)
            self._d.move_to_end(key)
            return self._d[key]


def num(params: Dict[str, Any], key: str, default, lo=None, hi=None, cast=float):
    """Read a numeric parameter with default and range validation (raises ApiError)."""
    v = params.get(key, default)
    try:
        if isinstance(v, bool):
            raise ValueError
        v = cast(v)
    except (TypeError, ValueError):
        raise ApiError(f"Parameter '{key}' must be a number.")
    if v != v or v in (float("inf"), float("-inf")):
        raise ApiError(f"Parameter '{key}' must be finite.")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ApiError(f"Parameter '{key}' must be between {lo} and {hi}.")
    return v


def choice(params: Dict[str, Any], key: str, default: str, options) -> str:
    v = params.get(key, default)
    if v not in options:
        raise ApiError(f"Parameter '{key}' must be one of: {', '.join(options)}.")
    return v


def flag(params: Dict[str, Any], key: str, default: bool = False) -> bool:
    v = params.get(key, default)
    if not isinstance(v, bool):
        raise ApiError(f"Parameter '{key}' must be true or false.")
    return v


def register_error_handlers(app) -> None:
    from flask import jsonify

    @app.errorhandler(ApiError)
    def _api_error(e):
        return jsonify({"error": e.message}), e.status

    @app.errorhandler(413)
    def _too_big(e):
        return jsonify({"error": f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)."}), 413

    @app.errorhandler(404)
    def _nf(e):
        return jsonify({"error": "Not found."}), 404

    @app.errorhandler(405)
    def _na(e):
        return jsonify({"error": "Method not allowed."}), 405

    @app.errorhandler(500)
    def _boom(e):
        app.logger.exception("Unhandled error")
        return jsonify({"error": "Internal error while processing the image."}), 500
