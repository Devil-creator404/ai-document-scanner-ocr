"""PDF export with Pillow (no extra dependencies)."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

PAGE_SIZES_MM = {"A4": (210.0, 297.0), "Letter": (215.9, 279.4)}


def image_to_pdf_bytes(image: np.ndarray, page: str = "A4", dpi: int = 200, margin_mm: float = 0.0) -> bytes:
    """Place the scan on a PDF page.

    page = 'A4' / 'Letter': the image is scaled to fit inside the page (orientation chosen automatically, white margins).
    page = 'fit': the PDF page has exactly the size of the image.
    """
    if not 72 <= dpi <= 600:
        raise ValueError("dpi must be between 72 and 600.")
    if image.dtype != np.uint8 or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("Expected a non-empty uint8 gray or RGB image.")
    pil = Image.fromarray(image)
    if pil.mode != "RGB" and pil.mode != "L":
        pil = pil.convert("RGB")
    if page != "fit":
        if page not in PAGE_SIZES_MM:
            raise ValueError("page must be 'A4', 'Letter' or 'fit'.")
        w_mm, h_mm = PAGE_SIZES_MM[page]
        if pil.width > pil.height:                                  # landscape scan -> landscape page
            w_mm, h_mm = h_mm, w_mm
        pw, ph = round(w_mm / 25.4 * dpi), round(h_mm / 25.4 * dpi)
        m = round(margin_mm / 25.4 * dpi)
        scale = min((pw - 2 * m) / pil.width, (ph - 2 * m) / pil.height)
        nw, nh = max(1, round(pil.width * scale)), max(1, round(pil.height * scale))
        canvas = Image.new(pil.mode, (pw, ph), 255 if pil.mode == "L" else (255, 255, 255))
        canvas.paste(pil.resize((nw, nh), Image.LANCZOS), ((pw - nw) // 2, (ph - nh) // 2))
        pil = canvas
    buf = io.BytesIO()
    pil.save(buf, format="PDF", resolution=float(dpi))
    return buf.getvalue()
