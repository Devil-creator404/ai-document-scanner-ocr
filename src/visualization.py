"""Drawing helpers."""
from __future__ import annotations

import cv2
import numpy as np


def draw_quad(image: np.ndarray, corners: np.ndarray, color=(255, 159, 67), thickness: int = 0) -> np.ndarray:
    """Draw the document outline and numbered corner handles on a copy of the image."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    t = thickness or max(2, round(max(out.shape[:2]) / 300))
    pts = np.asarray(corners, np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, color, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(np.asarray(corners)):
        cv2.circle(out, (int(x), int(y)), t * 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (int(x), int(y)), t * 3, color, t, cv2.LINE_AA)
        cv2.putText(out, str(i + 1), (int(x) + t * 4, int(y) - t * 4), cv2.FONT_HERSHEY_SIMPLEX, t * 0.45, color, t, cv2.LINE_AA)
    return out
