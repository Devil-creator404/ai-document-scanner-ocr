"""OCR tests. Tests that need Tesseract are skipped automatically when it is not installed."""
import os
import re
import unittest
from unittest import mock

import numpy as np

from helpers import OCR_AVAILABLE, default_photo, pdf_text
from src import detection, ocr, pipeline
from src import perspective as pe
from src import synthetic as syn

needs_tesseract = unittest.skipUnless(OCR_AVAILABLE, "Tesseract is not installed")


class TestStatusAndConfig(unittest.TestCase):
    def test_status_shape(self):
        st = ocr.status()
        self.assertEqual(set(st), {"available", "version", "languages", "message"})
        self.assertIsInstance(st["available"], bool)

    def test_missing_tesseract_is_handled_gracefully(self):
        fake = {"available": False, "version": None, "languages": [], "message": ocr.INSTALL_HINT}
        with mock.patch.object(ocr, "status", return_value=fake):
            with self.assertRaises(ocr.OCRNotAvailable) as ctx:
                ocr.extract_text(np.zeros((50, 50), np.uint8))
            self.assertIn("UB-Mannheim", str(ctx.exception))
            with self.assertRaises(ocr.OCRNotAvailable):
                ocr.detect_orientation(np.zeros((50, 50), np.uint8))
            with self.assertRaises(ocr.OCRNotAvailable):
                ocr.searchable_pdf(np.zeros((50, 50), np.uint8))

    def test_configure_uses_env_variable_when_path_exists(self):
        import pytesseract
        old = pytesseract.pytesseract.tesseract_cmd
        try:
            with mock.patch.dict(os.environ, {"TESSERACT_CMD": __file__}):
                ocr.configure()
                self.assertEqual(pytesseract.pytesseract.tesseract_cmd, __file__)
            with mock.patch.dict(os.environ, {"TESSERACT_CMD": "/definitely/not/here"}):
                ocr.configure()                                           # ignored: falls back to PATH / defaults
                self.assertNotEqual(pytesseract.pytesseract.tesseract_cmd, "/definitely/not/here")
        finally:
            pytesseract.pytesseract.tesseract_cmd = old

    def test_language_validation(self):
        self.assertEqual(ocr.validate_lang("eng", ["eng"]), "eng")
        self.assertEqual(ocr.validate_lang("eng+deu", ["eng", "deu"]), "eng+deu")
        for bad in ("eng; rm -rf /", "../../etc/passwd", "", "e", None, 5, "eng+", "a" * 40):
            with self.assertRaises(ocr.OCRError, msg=str(bad)):
                ocr.validate_lang(bad, ["eng"])
        with self.assertRaises(ocr.OCRError) as ctx:
            ocr.validate_lang("xyz", ["eng"])
        self.assertIn("Installed: eng", str(ctx.exception))


@needs_tesseract
class TestRealOcr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page, cls.photo, cls.truth = default_photo()

    def test_clean_page(self):
        r = ocr.extract_text(self.page)
        low = r.text.lower()
        for token in ("invoice", "2026", "acme", "1250", "business"):
            self.assertIn(token, low)
        self.assertGreater(r.confidence, 85)
        self.assertGreaterEqual(r.word_count, 15)

    def test_photo_to_scan_to_text_end_to_end(self):
        d = detection.detect_document(self.photo)
        out = pipeline.scan(self.photo, d.corners, pipeline.parse_scan_params({}))["result"]
        r = ocr.extract_text(out)
        self.assertIn("invoice 2026", r.text.lower())
        self.assertIn("1250 usd", r.text.lower())
        self.assertGreater(r.confidence, 80)

    def test_scan_modes_ranked_for_ocr(self):
        d = detection.detect_document(self.photo)
        conf = {m: ocr.extract_text(pipeline.scan(self.photo, d.corners, pipeline.parse_scan_params({"mode": m}))["result"]).confidence
                for m in ("enhanced", "bw")}
        self.assertGreater(conf["enhanced"], conf["bw"])                   # documented: binarisation hurts OCR here

    def test_orientation_detection_restores_upright_text(self):
        for k in (1, 2, 3):
            rotated = np.ascontiguousarray(np.rot90(self.page, k))
            deg = ocr.detect_orientation(rotated)
            self.assertEqual(deg, 90 * k)
            self.assertTrue(np.array_equal(pe.rotate_clockwise(rotated, deg), self.page))
        self.assertEqual(ocr.detect_orientation(self.page), 0)

    def test_orientation_of_sideways_photographed_pages(self):
        """Regression: Tesseract's OSD fails on landscape-shaped scans of portrait pages; we turn them to portrait first."""
        for k in (0, 1, 2, 3):
            rotated = np.ascontiguousarray(np.rot90(self.photo, k))
            corners = detection.detect_document(rotated).corners
            scan = pipeline.scan(rotated, corners, pipeline.parse_scan_params({"mode": "enhanced"}))["result"]
            deg = ocr.detect_orientation(scan)
            self.assertEqual(deg, (90 * k) % 360, f"k={k}")
            self.assertIn("invoice 2026", ocr.extract_text(pe.rotate_clockwise(scan, deg)).text.lower())

    def test_blank_page_returns_empty_text(self):
        r = ocr.extract_text(np.full((200, 300), 255, np.uint8))
        self.assertEqual(r.text, "")
        self.assertEqual(r.word_count, 0)
        self.assertEqual(r.confidence, 0.0)

    def test_blank_page_orientation_is_a_clean_error(self):
        with self.assertRaises(ocr.OCRError):
            ocr.detect_orientation(np.full((200, 300), 255, np.uint8))

    def test_invalid_requests(self):
        with self.assertRaises(ocr.OCRError):
            ocr.extract_text(self.page, "eng", psm=99)
        with self.assertRaises(ocr.OCRError):
            ocr.extract_text(self.page, "klingon")
        with self.assertRaises(ocr.OCRError):
            ocr.extract_text(np.zeros((0, 0), np.uint8))

    def test_searchable_pdf_contains_a_text_layer(self):
        pdf = ocr.searchable_pdf(self.page)
        self.assertTrue(pdf.startswith(b"%PDF"))
        text = pdf_text(pdf)
        if text is None:
            self.skipTest("pdftotext not installed")
        self.assertIn("INVOICE", text.upper())
        self.assertIn("ACME", text.upper())


if __name__ == "__main__":
    unittest.main()
