"""Tests for the scan pipeline and its parameter validation."""
import unittest

import numpy as np

from helpers import default_photo
from src import detection, enhancement, pipeline
from src.utils import ApiError


class TestParams(unittest.TestCase):
    def test_defaults(self):
        p = pipeline.parse_scan_params({})
        self.assertEqual((p["mode"], p["rotate"], p["shadows"], p["aspect"]), ("enhanced", 0, True, "auto"))

    def test_invalid_values(self):
        bad = [{"mode": "sepia"}, {"rotate": 45}, {"rotate": 360}, {"denoise": -1}, {"denoise": 99}, {"block": 2}, {"shadows": "yes"},
               {"sharpen": "a"}, {"aspect": "x"}, {"c": float("inf")}, {"deskew": 1}, {"trim": 50}, {"trim": -1}]
        for p in bad:
            with self.assertRaises(ApiError, msg=str(p)):
                pipeline.parse_scan_params(p)


class TestScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.photo, cls.truth = default_photo()
        cls.corners = detection.detect_document(cls.photo).corners

    def run_scan(self, **kw):
        return pipeline.scan(self.photo, self.corners, pipeline.parse_scan_params(kw))

    def test_default_scan_is_upright_portrait_and_even(self):
        r = self.run_scan()
        h, w = r["result"].shape[:2]
        self.assertGreater(h, w)
        self.assertAlmostEqual(w / h, 700 / 990, delta=0.01)
        self.assertEqual(r["aspect_method"], "perspective")
        self.assertEqual(r["plain"].shape[:2], r["result"].shape[:2])
        self.assertIsNotNone(r["focal_px"])

    def test_rotation_swaps_dimensions(self):
        a = self.run_scan()["result"].shape[:2]
        b = self.run_scan(rotate=90)["result"].shape[:2]
        self.assertEqual((a[1], a[0]), b)
        self.assertEqual(self.run_scan(rotate=180)["result"].shape[:2], a)

    def test_all_modes(self):
        for mode in enhancement.MODES:
            out = self.run_scan(mode=mode)["result"]
            self.assertEqual(out.ndim, 3 if mode == "color" else 2, mode)

    def test_snap_paper(self):
        r = self.run_scan(snap_paper=True)
        self.assertEqual(r["paper"], "A4")

    def test_edges_aspect_mode_is_distorted(self):
        r = self.run_scan(aspect="edges")
        self.assertEqual(r["aspect_method"], "edges")
        self.assertGreater(abs(r["aspect_ratio"] - 700 / 990), 0.1)

    def test_deskew_straightens_a_tilted_scan(self):
        tilted = enhancement.rotate_image(self.photo, 3.0)
        corners = detection.detect_document(tilted).corners
        r = pipeline.scan(tilted, corners, pipeline.parse_scan_params({"deskew": True}))
        # the table/page boundary rotates with the photo, so the scan is already straightened by the warp:
        self.assertLess(abs(enhancement.estimate_skew(enhancement.to_gray(r["plain"]))), 1.0)

    def test_trim_removes_the_rim(self):
        full = self.run_scan(trim=0)["result"].shape[:2]
        trimmed = self.run_scan(trim=5)["result"].shape[:2]
        self.assertAlmostEqual(trimmed[0] / full[0], 0.9, delta=0.01)
        self.assertAlmostEqual(trimmed[1] / full[1], 0.9, delta=0.01)
        self.assertEqual(self.run_scan(trim=10)["result"].shape[0] > 8, True)        # never trims the page away

    def test_invalid_corners_become_api_errors(self):
        for bad in ([[0, 0]] * 4, [[10, 10], [20, 10], [30, 10], [40, 10]]):
            with self.assertRaises(ApiError):
                pipeline.scan(self.photo, bad, pipeline.parse_scan_params({}))

    def test_max_side(self):
        r = pipeline.scan(self.photo, self.corners, pipeline.parse_scan_params({}), max_side=300)
        self.assertLessEqual(max(r["result"].shape[:2]), 300)
        self.assertGreaterEqual(max(r["result"].shape[:2]), 285)                 # 300 minus the default 1% trim per side


if __name__ == "__main__":
    unittest.main()
