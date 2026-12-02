"""Corner ordering, quadrilateral validation and the perspective (homography) warp."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

PAPER_ASPECTS = {"A4": 297 / 210, "Letter": 11 / 8.5}      # long side / short side


class PerspectiveError(ValueError):
    """Raised when the four corners cannot define a usable document."""


def order_points(pts: np.ndarray) -> np.ndarray:
    """Return the 4 points ordered top-left, top-right, bottom-right, bottom-left.

    Sorts by angle around the centroid (robust to rotated documents) and starts at the point
    with the smallest x + y (top-left).
    """
    p = np.asarray(pts, np.float32).reshape(-1, 2)
    if p.shape != (4, 2):
        raise PerspectiveError("Exactly four corner points are required.")
    centre = p.mean(axis=0)
    order = np.argsort(np.arctan2(p[:, 1] - centre[1], p[:, 0] - centre[0]))     # clockwise on screen (y down)
    p = p[order]
    start = int(np.argmin(p.sum(axis=1)))
    return np.roll(p, -start, axis=0).astype(np.float32)


def polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def is_convex(pts: np.ndarray) -> bool:
    """True if the (ordered) quadrilateral is convex and not self-intersecting."""
    signs = []
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(cross > 1e-9)
        if abs(cross) <= 1e-9:
            return False
    return all(signs) or not any(signs)


def validate_quad(pts, image_shape: Tuple[int, ...], min_area_fraction: float = 0.01) -> np.ndarray:
    """Validate user/auto corners and return them ordered and clipped to the image."""
    try:
        p = np.asarray(pts, np.float32).reshape(4, 2)
    except (ValueError, TypeError):
        raise PerspectiveError("Corners must be four (x, y) points.")
    if not np.all(np.isfinite(p)):
        raise PerspectiveError("Corner coordinates must be finite numbers.")
    h, w = image_shape[:2]
    p[:, 0] = np.clip(p[:, 0], 0, w - 1)
    p[:, 1] = np.clip(p[:, 1], 0, h - 1)
    ordered = order_points(p)
    if not is_convex(ordered):
        raise PerspectiveError("The four corners form a twisted or degenerate shape. Drag them to the paper's corners.")
    if polygon_area(ordered) < min_area_fraction * w * h:
        raise PerspectiveError("The selected area is too small to be a document.")
    return ordered


def output_size(pts: np.ndarray) -> Tuple[int, int]:
    """Width and height of the flattened page: the longer of each pair of opposite edges."""
    tl, tr, br, bl = pts
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return max(2, int(round(width))), max(2, int(round(height)))


def estimate_aspect_ratio(quad: np.ndarray, image_shape: Tuple[int, ...]) -> Optional[Tuple[float, float]]:
    """True width / height of a rectangle seen in perspective, plus the implied focal length (px).

    Method of Zhang & He ("Whiteboard scanning and image enhancement", 2007). Assumes square pixels,
    no skew and a principal point at the image centre, so it recovers the camera's focal length from the
    quadrilateral itself and then the rectangle's aspect ratio. Returns None when the geometry is
    degenerate (e.g. the camera faces the page squarely, so edge lengths are already right) or physically
    inconsistent with a rectangle - callers then fall back to edge lengths.
    """
    h, w = image_shape[:2]
    centre = np.array([w / 2.0, h / 2.0])
    tl, tr, br, bl = [np.append(np.asarray(p, float) - centre, 1.0) for p in quad]
    m1, m2, m3, m4 = tl, tr, bl, br
    d2 = np.dot(np.cross(m2, m4), m3)
    d3 = np.dot(np.cross(m3, m4), m2)
    if abs(d2) < 1e-9 or abs(d3) < 1e-9:
        return None
    k2 = np.dot(np.cross(m1, m4), m3) / d2
    k3 = np.dot(np.cross(m1, m4), m2) / d3
    n2, n3 = k2 * m2 - m1, k3 * m3 - m1
    denom = n2[2] * n3[2]
    if abs(denom) < 1e-9:
        return None
    f2 = -(n2[0] * n3[0] + n2[1] * n3[1]) / denom
    if not np.isfinite(f2) or f2 <= 1e-6:
        return None
    num = (n2[0] ** 2 + n2[1] ** 2) / f2 + n2[2] ** 2
    den = (n3[0] ** 2 + n3[1] ** 2) / f2 + n3[2] ** 2
    if num <= 0 or den <= 0:
        return None
    ratio = float(np.sqrt(num / den))
    if not 0.2 <= ratio <= 5.0:
        return None
    return ratio, float(np.sqrt(f2))


@dataclass
class WarpInfo:
    paper: Optional[str]            # "A4" / "Letter" when snapped
    aspect_method: str              # "perspective" (Zhang & He) or "edges"
    aspect_ratio: float             # width / height of the output
    focal_px: Optional[float]       # implied focal length, when estimated


def snap_to_paper(width: int, height: int, tolerance: float = 0.06) -> Tuple[int, int, Optional[str]]:
    """If the page ratio is within `tolerance` of A4 / Letter, adjust the height to the exact ratio."""
    portrait = height >= width
    long_s, short_s = (height, width) if portrait else (width, height)
    ratio = long_s / short_s
    for name, target in PAPER_ASPECTS.items():
        if abs(ratio - target) / target <= tolerance:
            new_long = int(round(short_s * target))
            return (short_s, new_long, name) if portrait else (new_long, short_s, name)
    return width, height, None


def four_point_transform(
    image: np.ndarray, pts, max_side: Optional[int] = None, snap_paper: bool = False, aspect: str = "auto"
) -> Tuple[np.ndarray, np.ndarray, WarpInfo]:
    """Warp the quadrilateral `pts` to a flat, upright rectangle.

    aspect = 'auto'  : recover the true page aspect ratio from the perspective (falls back to edge lengths)
             'edges' : use the lengths of the quadrilateral's edges
    Returns (warped image, 3x3 homography, WarpInfo).
    """
    if aspect not in ("auto", "edges"):
        raise PerspectiveError("aspect must be 'auto' or 'edges'.")
    quad = validate_quad(pts, image.shape)
    width, height = output_size(quad)
    method, focal = "edges", None
    if aspect == "auto":
        est = estimate_aspect_ratio(quad, image.shape)
        if est is not None:
            ratio, focal = est
            method = "perspective"
            # keep the resolution of the larger of the two candidate sizes
            a, b = (width, width / ratio), (height * ratio, height)
            width, height = max((a, b), key=lambda wh: wh[0] * wh[1])
            width, height = max(2, int(round(width))), max(2, int(round(height)))
    paper = None
    if snap_paper:
        width, height, paper = snap_to_paper(width, height)
    if max_side and max(width, height) > max_side:
        s = max_side / max(width, height)
        width, height = max(2, int(round(width * s))), max(2, int(round(height * s)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(image, M, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return warped, M, WarpInfo(paper, method, width / height, focal)


def rotate_clockwise(image: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate by a multiple of 90 degrees (clockwise)."""
    if degrees % 90 != 0:
        raise PerspectiveError("Rotation must be a multiple of 90 degrees.")
    return np.ascontiguousarray(np.rot90(image, k=-(degrees // 90) % 4))
