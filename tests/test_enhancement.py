"""Tests for shadow removal, denoising, contrast, binarisation, deskew and scan modes."""
import unittest

import cv2
import numpy as np

from src import enhancement as en
from src import synthetic as syn


def shaded_page():
    page = syn.render_page()
    ramp = np.linspace(0.45, 1.0, page.shape[1], dtype=np.float32)[None, :, None]
    return np.clip(page * ramp, 0, 255).astype(np.uint8), page


class TestShadows(unittest.TestCase):
    def test_background_becomes_even(self):
        shaded, page = shaded_page()
        gray = en.to_gray(shaded)
        bg_mask = en.to_gray(page) > 240                                  # background pixels of the clean page
        before = float(gray[bg_mask].std())
        after = float(en.remove_shadows(gray)[bg_mask].std())
        self.assertGreater(before, 30)
        self.assertLess(after, before / 5)
        self.assertGreater(float(en.remove_shadows(gray)[bg_mask].mean()), 235)

    def test_text_survives_shadow_removal(self):
        shaded, _ = shaded_page()
        out = en.remove_shadows(en.to_gray(shaded))
        self.assertLess(int(out.min()), 120)                              # dark ink still present

    def test_colour_input_keeps_three_channels(self):
        shaded, _ = shaded_page()
        self.assertEqual(en.remove_shadows(shaded).shape, shaded.shape)


class TestFilters(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.clean = np.full((120, 160), 200, np.uint8)
        self.noisy = np.clip(self.clean + rng.normal(0, 18, self.clean.shape), 0, 255).astype(np.uint8)

    def test_denoise_reduces_noise_and_zero_is_identity(self):
        self.assertLess(float(en.denoise(self.noisy, 12).std()), float(self.noisy.std()) / 2)
        self.assertIs(en.denoise(self.noisy, 0), self.noisy)
        self.assertEqual(en.denoise(np.dstack([self.noisy] * 3), 8).shape, (120, 160, 3))
        with self.assertRaises(ValueError):
            en.denoise(self.noisy, -1)

    def test_contrast_expands_dynamic_range(self):
        low = np.random.default_rng(1).integers(100, 130, (80, 80), dtype=np.uint8)
        self.assertGreater(int(np.ptp(en.enhance_contrast(low))), int(np.ptp(low)))
        with self.assertRaises(ValueError):
            en.enhance_contrast(low, 0)

    def test_sharpen_increases_edge_energy(self):
        img = cv2.GaussianBlur(en.to_gray(syn.render_page()), (0, 0), 2)
        lap = lambda x: float(cv2.Laplacian(x, cv2.CV_64F).var())
        self.assertGreater(lap(en.sharpen(img, 1.5)), lap(img))
        self.assertIs(en.sharpen(img, 0), img)
        with self.assertRaises(ValueError):
            en.sharpen(img, -1)

    def test_binarize_is_binary_with_white_background(self):
        out = en.binarize(en.to_gray(syn.render_page()), 31, 10)
        self.assertEqual(set(np.unique(out)), {0, 255})
        self.assertGreater(float((out == 255).mean()), 0.85)


class TestSkew(unittest.TestCase):
    def test_tilt_is_estimated_and_corrected(self):
        page = en.to_gray(syn.render_page())
        for tilt in (-4.0, -1.5, 2.0, 5.0):
            tilted = en.rotate_image(page, tilt)
            est = en.estimate_skew(tilted)
            self.assertAlmostEqual(est, -tilt, delta=0.5, msg=f"tilt {tilt}")
            self.assertLess(abs(en.estimate_skew(en.rotate_image(tilted, est))), 0.5)

    def test_straight_and_blank_pages(self):
        self.assertLess(abs(en.estimate_skew(en.to_gray(syn.render_page()))), 0.5)
        self.assertEqual(en.estimate_skew(np.full((200, 200), 255, np.uint8)), 0.0)

    def test_rotate_image_fills_with_white(self):
        out = en.rotate_image(np.zeros((100, 100), np.uint8), 20)
        self.assertEqual(out.shape, (100, 100))
        self.assertEqual(int(out[0, 0]), 255)


class TestScanModes(unittest.TestCase):
    def setUp(self):
        self.page = shaded_page()[0]

    def test_output_types(self):
        self.assertEqual(en.scan_effect(self.page, "color").shape, self.page.shape)
        for mode in ("gray", "enhanced", "bw"):
            out = en.scan_effect(self.page, mode)
            self.assertEqual(out.shape, self.page.shape[:2], mode)
            self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(set(np.unique(en.scan_effect(self.page, "bw"))), {0, 255})

    def test_every_mode_evens_the_background(self):
        bg = en.to_gray(syn.render_page()) > 240
        for mode in ("gray", "enhanced"):
            self.assertLess(float(en.scan_effect(self.page, mode)[bg].std()), 12, mode)
        self.assertGreater(float(en.to_gray(self.page)[bg].std()), 30)        # uncorrected page is far from even

    def test_options_are_applied(self):
        a = en.scan_effect(self.page, "enhanced", shadows=False)
        b = en.scan_effect(self.page, "enhanced", shadows=True)
        self.assertGreater(float(np.abs(a.astype(int) - b.astype(int)).mean()), 5)
        self.assertFalse(np.array_equal(en.scan_effect(self.page, "gray", sharpen_amount=1.0), en.scan_effect(self.page, "gray")))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            en.scan_effect(self.page, "sepia")
        with self.assertRaises(ValueError):
            en.scan_effect(self.page.astype(np.float32), "gray")


if __name__ == "__main__":
    unittest.main()
