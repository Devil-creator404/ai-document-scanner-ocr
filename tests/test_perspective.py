"""Tests for corner ordering, validation, perspective warp and aspect-ratio recovery."""
import itertools
import unittest

import cv2
import numpy as np

from helpers import default_photo
from src import perspective as pe
from src import synthetic as syn

RECT = np.array([[100, 100], [500, 100], [500, 400], [100, 400]], np.float32)        # tl tr br bl
POSES = [((-35, 20, 8), (-20, 10, 1500), 1100), ((-20, -25, -5), (30, -40, 1400), 1000),
         ((10, 35, 12), (0, 0, 1700), 1200), ((-50, 5, 0), (0, 80, 1300), 900)]


class TestOrderAndValidate(unittest.TestCase):
    def test_every_permutation_is_ordered_correctly(self):
        for perm in itertools.permutations(range(4)):
            self.assertTrue(np.allclose(pe.order_points(RECT[list(perm)]), RECT), perm)

    def test_rotated_quad_is_ordered_clockwise_from_top_left(self):
        quad = np.array([[300, 50], [520, 200], [380, 420], [140, 260]], np.float32)
        ordered = pe.order_points(quad[[2, 0, 3, 1]])
        self.assertEqual(ordered[0].tolist(), [300, 50])                                # smallest x + y
        self.assertTrue(pe.is_convex(ordered))

    def test_wrong_shape_rejected(self):
        with self.assertRaises(pe.PerspectiveError):
            pe.order_points(np.zeros((3, 2)))

    def test_validate_quad_rejections(self):
        shape = (600, 800, 3)
        concave = [[100, 100], [500, 100], [500, 400], [300, 200]]        # one corner inside the triangle of the others
        collinear = [[100, 100], [200, 100], [300, 100], [400, 100]]
        tiny = [[10, 10], [20, 10], [20, 20], [10, 20]]
        for bad in (concave, collinear, tiny, [[0, 0]] * 4, [[float("nan"), 0], [1, 1], [2, 2], [3, 3]], "abc", [[1, 2]] * 3):
            with self.assertRaises(pe.PerspectiveError, msg=str(bad)):
                pe.validate_quad(bad, shape)

    def test_crossed_corners_are_reordered_not_rejected(self):
        """Dragging one corner across another gives a 'bow tie' in drag order; ordering repairs it."""
        bow_tie = [[100, 100], [500, 400], [500, 100], [100, 400]]
        self.assertTrue(np.allclose(pe.validate_quad(bow_tie, (600, 800, 3)), RECT))

    def test_validate_quad_clips_to_image(self):
        out = pe.validate_quad([[-50, -50], [900, -20], [850, 700], [-10, 650]], (600, 800, 3))
        self.assertTrue(out[:, 0].min() >= 0 and out[:, 0].max() <= 799)
        self.assertTrue(out[:, 1].min() >= 0 and out[:, 1].max() <= 599)

    def test_geometry_helpers(self):
        self.assertAlmostEqual(pe.polygon_area(RECT), 400 * 300)
        self.assertEqual(pe.output_size(RECT), (400, 300))
        self.assertTrue(pe.is_convex(RECT))


class TestWarp(unittest.TestCase):
    def test_axis_aligned_quad_reproduces_the_crop(self):
        noise = np.random.default_rng(0).integers(0, 255, (500, 600, 3), dtype=np.uint8)
        img = cv2.GaussianBlur(noise, (0, 0), 6)                       # smooth: a sub-pixel shift must not matter
        warped, _, info = pe.four_point_transform(img, RECT, aspect="edges")
        crop = img[100:400, 100:500]
        self.assertEqual(warped.shape[:2], (300, 400))
        self.assertLess(float(np.abs(warped.astype(float)[2:-2, 2:-2] - crop.astype(float)[2:-2, 2:-2]).mean()), 3.0)

    def test_page_is_recovered_from_a_perspective_photo(self):
        page, photo, truth = default_photo()
        warped, _, info = pe.four_point_transform(photo, truth, aspect="auto")
        self.assertEqual(info.aspect_method, "perspective")
        self.assertAlmostEqual(info.aspect_ratio, 700 / 990, delta=0.005)
        ref = cv2.resize(page, (warped.shape[1], warped.shape[0]), interpolation=cv2.INTER_AREA)
        diff = np.abs(cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(float) - cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY))
        # compare structure ignoring the shadow gradient: correlation of the dark-ink masks
        ink_w, ink_r = (cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY) < 110), (cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY) < 110)
        iou = np.logical_and(ink_w, ink_r).sum() / max(1, np.logical_or(ink_w, ink_r).sum())
        self.assertGreater(iou, 0.6)

    def test_max_side_limits_output(self):
        _, photo, truth = default_photo()
        warped, _, _ = pe.four_point_transform(photo, truth, max_side=400)
        self.assertEqual(max(warped.shape[:2]), 400)

    def test_invalid_aspect_mode(self):
        with self.assertRaises(pe.PerspectiveError):
            pe.four_point_transform(np.zeros((100, 100, 3), np.uint8), [[0, 0], [99, 0], [99, 99], [0, 99]], aspect="x")

    def test_rotate_clockwise(self):
        img = np.arange(12, dtype=np.uint8).reshape(3, 4)
        self.assertEqual(pe.rotate_clockwise(img, 90).shape, (4, 3))
        self.assertTrue(np.array_equal(pe.rotate_clockwise(pe.rotate_clockwise(img, 90), 270), img))
        self.assertTrue(np.array_equal(pe.rotate_clockwise(img, 360), img))
        self.assertEqual(pe.rotate_clockwise(img, 90)[0, 0], img[2, 0])                 # clockwise: bottom-left -> top-left
        with self.assertRaises(pe.PerspectiveError):
            pe.rotate_clockwise(img, 45)


class TestAspectRatioRecovery(unittest.TestCase):
    def test_true_aspect_and_focal_length_recovered_on_valid_poses(self):
        for rot, t, f in POSES:
            q = pe.order_points(syn.pose_corners((700, 990), f, rot, t))
            ar, fe = pe.estimate_aspect_ratio(q, (900, 1200))
            self.assertAlmostEqual(ar, 700 / 990, delta=0.003, msg=str(rot))
            self.assertAlmostEqual(fe / f, 1.0, delta=0.01, msg=str(rot))

    def test_edge_lengths_alone_are_badly_wrong_under_tilt(self):
        q = pe.order_points(syn.pose_corners((700, 990), 900, (-50, 5, 0), (0, 80, 1300)))
        w, h = pe.output_size(q)
        self.assertGreater(abs(w / h - 700 / 990) / (700 / 990), 0.3)       # > 30% off: why the estimator matters

    def test_works_for_other_page_shapes(self):
        q = pe.order_points(syn.pose_corners((850, 1100), 1100, (-30, 15, 5), (0, 0, 1700)))
        self.assertAlmostEqual(pe.estimate_aspect_ratio(q, (900, 1200))[0], 850 / 1100, delta=0.004)

    def test_degenerate_cases_return_none(self):
        self.assertIsNone(pe.estimate_aspect_ratio(RECT, (600, 800)))                              # camera faces the page
        self.assertIsNone(pe.estimate_aspect_ratio(pe.order_points(syn.ARBITRARY_CORNERS), (900, 1200)))   # not a camera view

    def test_auto_falls_back_to_edges_when_undetermined(self):
        img = np.zeros((600, 800, 3), np.uint8)
        _, _, info = pe.four_point_transform(img, RECT, aspect="auto")
        self.assertEqual(info.aspect_method, "edges")

    def test_auto_beats_edges_on_a_tilted_page(self):
        _, photo, truth = default_photo()
        _, _, auto = pe.four_point_transform(photo, truth, aspect="auto")
        _, _, edges = pe.four_point_transform(photo, truth, aspect="edges")
        self.assertLess(abs(auto.aspect_ratio - 700 / 990), abs(edges.aspect_ratio - 700 / 990) / 10)


class TestSnapToPaper(unittest.TestCase):
    def test_snaps_near_a4_and_letter(self):
        w, h, name = pe.snap_to_paper(600, 830)                 # 1.383 -> A4 (1.414)
        self.assertEqual(name, "A4")
        self.assertAlmostEqual(h / w, 297 / 210, places=2)
        self.assertEqual(pe.snap_to_paper(830, 600)[2], "A4")       # landscape stays landscape
        self.assertGreater(pe.snap_to_paper(830, 600)[0], pe.snap_to_paper(830, 600)[1])
        self.assertEqual(pe.snap_to_paper(600, 770)[2], "Letter")

    def test_no_snap_for_unusual_ratio(self):
        self.assertEqual(pe.snap_to_paper(600, 600), (600, 600, None))
        self.assertEqual(pe.snap_to_paper(300, 900)[2], None)

    def test_snap_through_transform(self):
        _, photo, truth = default_photo()
        warped, _, info = pe.four_point_transform(photo, truth, snap_paper=True)
        self.assertEqual(info.paper, "A4")
        self.assertAlmostEqual(warped.shape[0] / warped.shape[1], 297 / 210, places=2)


if __name__ == "__main__":
    unittest.main()
