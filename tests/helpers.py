"""Shared test fixtures."""
import shutil
import subprocess
import tempfile

import numpy as np

from src import ocr, synthetic as syn

OCR_AVAILABLE = ocr.is_available()


def default_photo(**kw):
    page = syn.render_page()
    photo, truth = syn.photograph(page, **kw)
    return page, photo, truth


def corner_errors(found, truth):
    return np.linalg.norm(np.asarray(found) - np.asarray(truth), axis=1)


def pdf_text(pdf_bytes):
    """Extract text from a PDF with poppler's pdftotext (None if not installed)."""
    exe = shutil.which("pdftotext")
    if not exe:
        return None
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(pdf_bytes); f.flush()
        return subprocess.run([exe, f.name, "-"], capture_output=True, text=True, timeout=30).stdout
