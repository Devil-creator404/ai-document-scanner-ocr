"""Render a synthetic document and 'photograph' it (perspective, shadow, textured table, noise).

Used by the tests and by scripts/generate_sample_images.py. The true page corners are returned,
so detection accuracy can be measured exactly. These are computer-generated images, not photographs.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

PAGE_W, PAGE_H = 700, 990          # A4-like portrait page (ratio 1.414)
DEFAULT_LINES = (
    "INVOICE 2026",
    "Customer: ACME Corporation",
    "Total due: 1250 USD",
    "Payment within 30 days",
    "Thank you for your business",
)
ARBITRARY_CORNERS = np.array([[190, 110], [960, 170], [1020, 810], [140, 740]], np.float32)   # NOT a valid camera view


def pose_corners(
    page_wh: Tuple[int, int] = (PAGE_W, PAGE_H),
    focal: float = 1100.0,
    rot_deg: Sequence[float] = (-35, 20, 8),
    t: Sequence[float] = (-20, 10, 1500),
    canvas: Tuple[int, int] = (1200, 900),
) -> np.ndarray:
    """Image corners (tl, tr, br, bl) of a page seen by a REAL pinhole camera (principal point at the image centre)."""
    w, h = page_wh
    cw, ch = canvas
    obj = np.float32([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    K = np.array([[focal, 0, cw / 2], [0, focal, ch / 2], [0, 0, 1.0]])
    pts, _ = cv2.projectPoints(obj, np.deg2rad(rot_deg).astype(np.float64).reshape(3, 1), np.array(t, np.float64).reshape(3, 1), K, None)
    return pts.reshape(4, 2).astype(np.float32)


DEFAULT_CORNERS = pose_corners()


def render_page(lines: Sequence[str] = DEFAULT_LINES, size: Tuple[int, int] = (PAGE_W, PAGE_H)) -> np.ndarray:
    """White page with a bold title and several lines of black text (RGB)."""
    w, h = size
    page = np.full((h, w, 3), 252, np.uint8)
    y = 120
    for i, line in enumerate(lines):
        scale, thick = (1.9, 4) if i == 0 else (1.05, 2)
        cv2.putText(page, line, (50, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thick, cv2.LINE_AA)
        y += 110 if i == 0 else 95
    cv2.line(page, (50, 160), (w - 50, 160), (20, 20, 20), 3)
    cv2.rectangle(page, (50, 640), (w - 50, 900), (20, 20, 20), 2)
    return page


def photograph(
    page: np.ndarray,
    corners: np.ndarray = DEFAULT_CORNERS,
    canvas: Tuple[int, int] = (1200, 900),
    shadow: bool = True,
    seed: int = 0,
    noise: float = 3.0,
    table_gray: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Place `page` onto a wood-like table with the given perspective. Returns (photo, ordered true corners).

    table_gray: if given, the table is a plain surface of that grey level (e.g. 240 = white paper on a white table,
    a hard case for automatic detection).
    """
    cw, ch = canvas
    rng = np.random.default_rng(seed)
    table = np.zeros((ch, cw, 3), np.float32)
    base = np.array([95, 62, 38], np.float32)                       # brown (RGB)
    streaks = cv2.GaussianBlur(rng.normal(0, 1, (ch, cw)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=2)
    table[:] = base + streaks[..., None] * 90
    table = np.clip(table, 0, 255).astype(np.uint8)
    if table_gray is not None:
        table = np.clip(table_gray + rng.normal(0, 3, table.shape), 0, 255).astype(np.uint8)

    h, w = page.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.asarray(corners, np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, M, (cw, ch), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (cw, ch), flags=cv2.INTER_LINEAR)
    photo = table.copy()
    if shadow:                                                       # soft shadow gradient across the page
        ramp = np.linspace(0.62, 1.0, cw, dtype=np.float32)[None, :, None]
        warped = np.clip(warped.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
    inside = mask > 127
    photo[inside] = warped[inside]
    photo = cv2.GaussianBlur(photo, (3, 3), 0.8)
    if noise > 0:
        photo = np.clip(photo + rng.normal(0, noise, photo.shape), 0, 255).astype(np.uint8)
    return photo, dst.copy()
