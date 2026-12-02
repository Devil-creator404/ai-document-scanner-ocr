"""Tests for automatic document boundary detection against known true corners."""
import unittest

import cv2
import numpy as np

from helpers import corner_errors, default_photo
from src import detection as det
from src import perspective as pe
from src import synthetic as syn

TOL_PX = 12          # observed max error on 1200x900 images is ~5 px; 12 px leaves margin


class TestDetection(unittest.TestCase):
    def test_default_photo(self):
        _, photo, truth = default_photo()
        d = det.detect_document(photo)
        self.assertTrue(d.found)
        self.assertEqual(d.method, "edges")
        self.assertLess(corner_errors(d.corners, truth).max(), TOL_PX)
        true_fraction = pe.polygon_area(truth) / (1200 * 900)
        self.assertAlmostEqual(d.area_fraction, true_fraction, delta=0.02)

    def test_several_poses_with_and_without_shadow(self):
        page = syn.render_page()
        poses = [((-20, -25, -5), (30, -40, 1400), 1000), ((10, 30, 12), (0, 0, 1800), 1200), ((-45, 10, 3), (-30, 30, 1500), 1000)]
        for i, (rot, t, f) in enumerate(poses):
            truth_q = syn.pose_corners(syn.PAGE_W and (syn.PAGE_W, syn.PAGE_H), f, rot, t)
            photo, truth = syn.photograph(page, truth_q, seed=i, shadow=bool(i % 2))
            d = det.detect_document(photo)
            self.assertTrue(d.found, f"pose {i}")
            self.assertLess(corner_errors(d.corners, truth).max(), TOL_PX, f"pose {i}")

    def test_corners_are_ordered_tl_tr_br_bl(self):
        _, photo, _ = default_photo()
        c = det.detect_document(photo).corners
        self.assertLess(c[0].sum(), c[2].sum())
        self.assertLess(c[0][0], c[1][0])
        self.assertLess(c[3][0], c[2][0])

    def test_brightness_strategy_works_on_its_own(self):
        _, photo, truth = default_photo()
        gray = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        quad = det._best_quad(det._brightness_candidates(gray, True), float(gray.size), 0.15)
        self.assertIsNotNone(quad)
        self.assertLess(corner_errors(quad, truth).max(), 25)

    def test_dark_document_on_light_background(self):
        _, photo, truth = default_photo()
        d = det.detect_document(255 - photo)
        self.assertTrue(d.found)
        self.assertLess(corner_errors(d.corners, truth).max(), 25)

    def test_fallback_when_there_is_no_document(self):
        for img in (np.full((600, 800, 3), 120, np.uint8),
                    np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)):
            d = det.detect_document(img)
            self.assertFalse(d.found)
            self.assertEqual(d.method, "fallback")
            self.assertEqual(d.corners.tolist(), [[0, 0], [799, 0], [799, 599], [0, 599]])

    def test_tiny_document_is_rejected_as_too_small(self):
        page = syn.render_page()
        small = syn.pose_corners(focal=1100, t=(0, 0, 5200))              # page covers only a few % of the frame
        photo, _ = syn.photograph(page, small)
        self.assertFalse(det.detect_document(photo).found)

    def test_works_on_large_and_small_images(self):
        _, photo, truth = default_photo()
        big = cv2.resize(photo, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
        d = det.detect_document(big)
        self.assertTrue(d.found)
        self.assertLess(corner_errors(d.corners, truth * 2).max(), 2 * TOL_PX)       # corners returned in INPUT coordinates
        small = cv2.resize(photo, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        self.assertTrue(det.detect_document(small).found)

    def test_known_failure_white_paper_on_white_table(self):
        """Documented limit: with no contrast at the page edge there is nothing to detect."""
        page = syn.render_page()
        photo, truth = syn.photograph(page, shadow=False, table_gray=240, seed=2, noise=2)
        d = det.detect_document(photo)
        self.assertFalse(d.found)
        self.assertEqual(d.method, "fallback")

    def test_known_failure_shadow_gives_a_confidently_wrong_outline(self):
        page = syn.render_page()
        photo, truth = syn.photograph(page, shadow=True, table_gray=246, seed=2, noise=2)
        d = det.detect_document(photo)
        self.assertTrue(d.found)
        self.assertGreater(corner_errors(d.corners, truth).max(), 40)        # wrong - the user must drag the handles

    def test_manual_corners_rescue_the_hard_cases(self):
        """With the true corners (what a user would drag into place) the scan and OCR work even where detection fails."""
        from helpers import OCR_AVAILABLE
        from src import ocr, pipeline
        page = syn.render_page()
        for kw in ({"shadow": False, "table_gray": 240}, {"shadow": True, "table_gray": 246}):
            photo, truth = syn.photograph(page, seed=2, noise=2, **kw)
            out = pipeline.scan(photo, truth, pipeline.parse_scan_params({}))["result"]
            self.assertAlmostEqual(out.shape[1] / out.shape[0], 700 / 990, delta=0.01)
            if OCR_AVAILABLE:
                self.assertIn("invoice 2026", ocr.extract_text(out).text.lower())

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            det.detect_document(np.zeros((100, 100), np.uint8))


if __name__ == "__main__":
    unittest.main()
