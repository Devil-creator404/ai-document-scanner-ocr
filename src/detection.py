"""Automatic document boundary detection (edges first, brightness segmentation as a second try)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from src.perspective import is_convex, order_points, polygon_area


@dataclass
class DocumentDetection:
    corners: np.ndarray        # (4, 2) float32 ordered tl, tr, br, bl in INPUT-image coordinates
    method: str                # "edges" | "brightness" | "fallback"
    found: bool
    area_fraction: float       # quadrilateral area / image area


def _quad_from_contour(contour: np.ndarray) -> Optional[np.ndarray]:
    """Approximate a contour by a convex quadrilateral (None if impossible)."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in (0.015, 0.02, 0.03, 0.04, 0.06):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = order_points(approx.reshape(4, 2))
            if is_convex(quad):
                return quad
    return None


def _best_quad(contours: List[np.ndarray], image_area: float, min_frac: float, max_frac: float = 0.97) -> Optional[np.ndarray]:
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
        area = cv2.contourArea(c)
        if not min_frac * image_area <= area <= max_frac * image_area:
            continue
        quad = _quad_from_contour(c)
        if quad is not None and polygon_area(quad) >= min_frac * image_area:
            return quad
    return None


def _edge_candidates(gray: np.ndarray) -> List[np.ndarray]:
    med = float(np.median(gray))
    edges = cv2.Canny(gray, int(max(0, 0.66 * med)), int(min(255, 1.33 * med + 20)))
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def _brightness_candidates(gray: np.ndarray, bright_document: bool) -> List[np.ndarray]:
    mode = cv2.THRESH_BINARY if bright_document else cv2.THRESH_BINARY_INV
    _, mask = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)
    k = max(5, int(min(gray.shape) * 0.03) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def detect_document(image: np.ndarray, work_height: int = 600, min_area_fraction: float = 0.15) -> DocumentDetection:
    """Find the document's four corners.

    1. Canny edges -> contours -> largest convex 4-sided contour.
    2. Otsu brightness segmentation (paper brighter than the background, then the opposite).
    3. Fallback: the whole image (found=False) - the UI then asks the user to place the corners manually.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")
    h, w = image.shape[:2]
    scale = work_height / h if h > work_height else 1.0
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA) if scale != 1.0 else image
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    area = float(gray.shape[0] * gray.shape[1])

    for method, getter in (
        ("edges", lambda: _edge_candidates(gray)),
        ("brightness", lambda: _brightness_candidates(gray, True)),
        ("brightness", lambda: _brightness_candidates(gray, False)),
    ):
        quad = _best_quad(getter(), area, min_area_fraction)
        if quad is not None:
            quad = (quad / scale).astype(np.float32)
            quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
            quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
            return DocumentDetection(quad, method, True, polygon_area(quad) / (w * h))

    full = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return DocumentDetection(full, "fallback", False, 1.0)
