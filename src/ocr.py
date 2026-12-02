"""OCR through Tesseract (pytesseract), with graceful handling of a missing installation."""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np
import pytesseract

WINDOWS_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]
ALLOWED_PSM = (3, 4, 6, 7, 11, 12)
INSTALL_HINT = (
    "Tesseract OCR is not installed or not on PATH. On Windows install it from "
    "https://github.com/UB-Mannheim/tesseract/wiki and either add its folder to PATH or set the "
    "TESSERACT_CMD environment variable to tesseract.exe."
)
_LANG_RE = re.compile(r"^[A-Za-z0-9_]{2,20}(\+[A-Za-z0-9_]{2,20}){0,3}$")


class OCRNotAvailable(RuntimeError):
    """Tesseract is missing."""


class OCRError(ValueError):
    """Invalid OCR request (bad language, unreadable image...)."""


@dataclass
class OCRResult:
    text: str
    confidence: float      # mean word confidence 0-100 (None-safe: 0.0 if no words)
    word_count: int
    lang: str


def configure() -> None:
    """Locate the tesseract executable: TESSERACT_CMD env var, PATH, then common Windows folders."""
    cmd = os.environ.get("TESSERACT_CMD")
    if cmd and os.path.exists(cmd):
        pytesseract.pytesseract.tesseract_cmd = cmd
        return
    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return
    for p in WINDOWS_PATHS:
        if os.path.exists(p):
            pytesseract.pytesseract.tesseract_cmd = p
            return


def status() -> Dict[str, object]:
    """Availability, version and installed languages (never raises)."""
    configure()
    try:
        version = str(pytesseract.get_tesseract_version())
        langs = sorted(l for l in pytesseract.get_languages(config="") if l != "osd")
        return {"available": True, "version": version, "languages": langs, "message": "Tesseract is ready."}
    except Exception:
        return {"available": False, "version": None, "languages": [], "message": INSTALL_HINT}


def is_available() -> bool:
    return bool(status()["available"])


def _require() -> List[str]:
    st = status()
    if not st["available"]:
        raise OCRNotAvailable(INSTALL_HINT)
    return st["languages"]


def validate_lang(lang: str, installed: List[str]) -> str:
    if not isinstance(lang, str) or not _LANG_RE.match(lang):
        raise OCRError("Language must look like 'eng' or 'eng+deu'.")
    missing = [l for l in lang.split("+") if l not in installed]
    if missing:
        raise OCRError(f"Language data not installed: {', '.join(missing)}. Installed: {', '.join(installed) or 'none'}.")
    return lang


def extract_text(image: np.ndarray, lang: str = "eng", psm: int = 3, timeout: int = 60) -> OCRResult:
    """Run OCR on a gray / RGB image."""
    installed = _require()
    lang = validate_lang(lang, installed)
    if psm not in ALLOWED_PSM:
        raise OCRError(f"Page segmentation mode must be one of {ALLOWED_PSM}.")
    if image.size == 0:
        raise OCRError("Empty image.")
    config = f"--psm {int(psm)}"
    try:
        data = pytesseract.image_to_data(image, lang=lang, config=config, output_type=pytesseract.Output.DICT, timeout=timeout)
        text = pytesseract.image_to_string(image, lang=lang, config=config, timeout=timeout)
    except RuntimeError as exc:                         # pytesseract raises RuntimeError on timeout
        raise OCRError(f"OCR failed: {exc}")
    confs = [float(c) for c, t in zip(data["conf"], data["text"]) if t.strip() and float(c) >= 0]
    return OCRResult(text.strip(), float(np.mean(confs)) if confs else 0.0, len(confs), lang)


def _upscale(image: np.ndarray, target: int = 1600) -> np.ndarray:
    s = target / max(image.shape[:2])
    return cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else image


def _osd_rotation(image: np.ndarray) -> int:
    osd = pytesseract.image_to_osd(_upscale(image), config="--psm 0")
    m = re.search(r"Rotate:\s*(\d+)", osd)
    if not m:
        raise ValueError("no rotation in OSD output")
    return int(m.group(1)) % 360


def detect_orientation(image: np.ndarray) -> int:
    """Degrees to rotate CLOCKWISE (0/90/180/270) so the text reads upright. Raises OCRError if undecidable.

    Tesseract's orientation detector (OSD) is reliable on portrait pages but often gives up on sideways
    (landscape-shaped) scans of portrait documents, so a landscape image is first turned to portrait and
    the quarter turn is added back to the answer.
    """
    _require()
    h, w = image.shape[:2]
    pre = 90 if w > h else 0                                    # turn sideways pages to portrait first
    base = np.ascontiguousarray(np.rot90(image, k=-(pre // 90) % 4)) if pre else image
    for candidate, offset in ((base, pre),):
        try:
            return (offset + _osd_rotation(candidate)) % 360
        except Exception:
            pass
    if pre:                                                     # second chance: genuinely landscape document
        try:
            return _osd_rotation(image) % 360
        except Exception:
            pass
    raise OCRError("Orientation could not be detected (too little text?). Use the rotate buttons instead.")


def searchable_pdf(image: np.ndarray, lang: str = "eng") -> bytes:
    """PDF with the page image and an invisible, selectable text layer."""
    installed = _require()
    lang = validate_lang(lang, installed)
    try:
        return pytesseract.image_to_pdf_or_hocr(image, lang=lang, extension="pdf", timeout=120)
    except RuntimeError as exc:
        raise OCRError(f"Searchable PDF failed: {exc}")
