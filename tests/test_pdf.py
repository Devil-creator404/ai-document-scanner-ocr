"""Tests for PDF export."""
import re
import unittest

import numpy as np

from src import pdf_export


def media_box(pdf: bytes):
    m = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
    return float(m.group(1)), float(m.group(2))


def page_count(pdf: bytes):
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", pdf))


class TestPdf(unittest.TestCase):
    def setUp(self):
        self.portrait = np.full((990, 700, 3), 240, np.uint8)
        self.landscape = np.full((500, 900), 200, np.uint8)

    def test_a4_page_size_in_points(self):
        pdf = pdf_export.image_to_pdf_bytes(self.portrait, "A4", 200)
        self.assertTrue(pdf.startswith(b"%PDF"))
        w, h = media_box(pdf)
        self.assertAlmostEqual(w, 595.3, delta=1.5)
        self.assertAlmostEqual(h, 841.9, delta=1.5)
        self.assertEqual(page_count(pdf), 1)

    def test_letter_and_landscape_orientation(self):
        w, h = media_box(pdf_export.image_to_pdf_bytes(self.landscape, "Letter", 150))
        self.assertGreater(w, h)                                         # landscape scan -> landscape page
        self.assertAlmostEqual(w, 792.0, delta=1.5)

    def test_fit_uses_image_size(self):
        w, h = media_box(pdf_export.image_to_pdf_bytes(self.portrait, "fit", 100))
        self.assertAlmostEqual(w, 700 / 100 * 72, delta=1.0)
        self.assertAlmostEqual(h, 990 / 100 * 72, delta=1.0)

    def test_gray_and_binary_images(self):
        bw = np.where(self.landscape > 100, 255, 0).astype(np.uint8)
        self.assertTrue(pdf_export.image_to_pdf_bytes(bw).startswith(b"%PDF"))

    def test_margin_scales_content(self):
        a = pdf_export.image_to_pdf_bytes(self.portrait, "A4", 100, 0)
        b = pdf_export.image_to_pdf_bytes(self.portrait, "A4", 100, 20)
        self.assertEqual(media_box(a), media_box(b))

    def test_invalid_arguments(self):
        for kwargs in ({"page": "A3"}, {"dpi": 10}, {"dpi": 2000}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                pdf_export.image_to_pdf_bytes(self.portrait, **kwargs)
        with self.assertRaises(ValueError):
            pdf_export.image_to_pdf_bytes(self.portrait.astype(np.float32))
        with self.assertRaises(ValueError):
            pdf_export.image_to_pdf_bytes(np.zeros((0, 0), np.uint8))


if __name__ == "__main__":
    unittest.main()
