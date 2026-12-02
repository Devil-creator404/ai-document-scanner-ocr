"""Scan-style enhancement: shadow removal, denoising, contrast, sharpening, binarisation, deskew."""
from __future__ import annotations

import cv2
import numpy as np

MODES = ("color", "gray", "enhanced", "bw")


def _odd(k: int, minimum: int = 3) -> int:
    k = max(int(minimum), int(k))
    return k if k % 2 == 1 else k + 1


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def remove_shadows(image: np.ndarray, ksize: int = 31) -> np.ndarray:
    """Divide by an estimate of the page background (dilate removes thin text, median smooths it).

    Works per channel for colour images. The result has an even, near-white background.
    """
    if image.ndim == 3:
        return np.dstack([remove_shadows(image[:, :, i], ksize) for i in range(3)])
    k = _odd(ksize)
    background = cv2.medianBlur(cv2.dilate(image, np.ones((7, 7), np.uint8)), k)
    return cv2.divide(image, np.maximum(background, 1), scale=255)


def denoise(image: np.ndarray, strength: float = 0) -> np.ndarray:
    """Non-local-means denoising (strength 0 = off)."""
    if strength < 0:
        raise ValueError("Denoise strength must be >= 0.")
    if strength == 0:
        return image
    if image.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, float(strength), float(strength), 7, 21)
    return cv2.fastNlMeansDenoising(image, None, float(strength), 7, 21)


def enhance_contrast(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE on a grayscale image."""
    if clip <= 0:
        raise ValueError("Contrast clip must be positive.")
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(tile, tile)).apply(gray)


def sharpen(image: np.ndarray, amount: float = 0.0) -> np.ndarray:
    """Unsharp mask (amount 0 = off)."""
    if amount < 0:
        raise ValueError("Sharpen amount must be >= 0.")
    if amount == 0:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), 1.5)
    return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)


def binarize(gray: np.ndarray, block: int = 31, c: float = 10) -> np.ndarray:
    """Adaptive (local) Gaussian threshold -> clean black text on white."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, _odd(block), float(c))


def estimate_skew(gray: np.ndarray, max_angle: float = 10.0, step: float = 0.25) -> float:
    """Estimate the tilt of the text lines (degrees) with a projection-profile search.

    The correct angle makes the row sums of the ink image most 'peaky' (text lines vs. gaps).
    Returns the angle to pass to rotate_image() to straighten the page. Returns 0 for blank pages.
    """
    small = gray
    if max(gray.shape) > 800:
        s = 800 / max(gray.shape)
        small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(cv2.GaussianBlur(small, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    if np.count_nonzero(ink) < 50:
        return 0.0
    h, w = ink.shape
    centre = (w / 2, h / 2)
    best_angle, best_score = 0.0, -1.0
    for a in np.arange(-max_angle, max_angle + 1e-9, step):
        rot = cv2.warpAffine(ink, cv2.getRotationMatrix2D(centre, float(a), 1.0), (w, h), flags=cv2.INTER_NEAREST)
        profile = rot.sum(axis=1).astype(np.float64)
        score = float(np.sum(np.diff(profile) ** 2))
        if score > best_score:
            best_angle, best_score = float(a), score
    return best_angle


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate by `angle` degrees about the centre, filling the corners with white."""
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
    fill = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def scan_effect(
    image: np.ndarray,
    mode: str = "enhanced",
    shadows: bool = True,
    denoise_strength: float = 0,
    contrast: bool = True,
    sharpen_amount: float = 0.0,
    block: int = 31,
    c: float = 10,
) -> np.ndarray:
    """Produce the final scanned look.

    color    - shadow-corrected colour page
    gray     - shadow-corrected grayscale
    enhanced - grayscale + shadows + denoise + CLAHE + sharpening (best for OCR and reading)
    bw       - enhanced, then adaptive binarisation (photocopy look)
    """
    if mode not in MODES:
        raise ValueError(f"Mode must be one of {', '.join(MODES)}.")
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError("Expected a uint8 gray or RGB image.")
    if mode == "color":
        out = remove_shadows(image) if shadows else image
        out = denoise(out, denoise_strength)
        return sharpen(out, sharpen_amount)
    gray = to_gray(image)
    if shadows:
        gray = remove_shadows(gray)
    gray = denoise(gray, denoise_strength)
    if mode == "gray":
        return sharpen(gray, sharpen_amount)
    if contrast:
        gray = enhance_contrast(gray)
    gray = sharpen(gray, sharpen_amount)
    return binarize(gray, block, c) if mode == "bw" else gray
