"""Scan pipeline: validate corners -> perspective warp -> rotate -> deskew -> enhance."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src import enhancement, perspective
from src.utils import ApiError, choice, flag, num


def parse_scan_params(p: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the scan parameters coming from the browser."""
    rot = num(p, "rotate", 0, 0, 270, int)
    if rot % 90:
        raise ApiError("Parameter 'rotate' must be 0, 90, 180 or 270.")
    return {
        "rotate": rot,
        "mode": choice(p, "mode", "enhanced", enhancement.MODES),
        "shadows": flag(p, "shadows", True),
        "denoise": num(p, "denoise", 0, 0, 30, float),
        "contrast": flag(p, "contrast", True),
        "sharpen": num(p, "sharpen", 0, 0, 3, float),
        "block": num(p, "block", 31, 3, 151, int),
        "c": num(p, "c", 10, -20, 50, float),
        "deskew": flag(p, "deskew", False),
        "snap_paper": flag(p, "snap_paper", False),
        "aspect": choice(p, "aspect", "auto", ("auto", "edges")),
        "trim": num(p, "trim", 1.0, 0, 10, float),
    }


def scan(image: np.ndarray, corners, opts: Dict[str, Any], max_side: int = 2400) -> Dict[str, Any]:
    """Run the full pipeline. Returns the plain (flattened) page, the enhanced page and diagnostics."""
    try:
        warped, _, info = perspective.four_point_transform(
            image, corners, max_side=max_side, snap_paper=opts["snap_paper"], aspect=opts["aspect"])
    except perspective.PerspectiveError as exc:
        raise ApiError(str(exc))
    if opts["trim"] > 0:                                   # cut the thin rim of table that corner inaccuracy lets in
        h, w = warped.shape[:2]
        dy, dx = int(round(h * opts["trim"] / 100)), int(round(w * opts["trim"] / 100))
        if h - 2 * dy >= 8 and w - 2 * dx >= 8:
            warped = warped[dy:h - dy, dx:w - dx]
    if opts["rotate"]:
        warped = perspective.rotate_clockwise(warped, opts["rotate"])
    skew = 0.0
    if opts["deskew"]:
        skew = enhancement.estimate_skew(enhancement.to_gray(warped))
        if abs(skew) >= 0.2:
            warped = enhancement.rotate_image(warped, skew)
    result = enhancement.scan_effect(
        warped, opts["mode"], opts["shadows"], opts["denoise"], opts["contrast"], opts["sharpen"], opts["block"], opts["c"]
    )
    return {"plain": warped, "result": result, "skew_deg": skew, "paper": info.paper,
            "aspect_method": info.aspect_method, "aspect_ratio": info.aspect_ratio, "focal_px": info.focal_px}
