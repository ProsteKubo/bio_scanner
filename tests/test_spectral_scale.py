import unittest

import numpy as np

from bio_scanner.spectral import MAX_PERIOD, MIN_PERIOD, assess, ridge_band


class SpectralScaleTests(unittest.TestCase):
    @staticmethod
    def pixels(amplitude=24):
        y, x = np.indices((102, 116))
        period = np.where(x < 58, 6, 12)
        return np.rint(135 + amplitude * np.cos(2 * np.pi * y / period)).astype(np.uint8)

    def quality(self, scale=None, method=None, **kwargs):
        return assess(self.pixels(), (0, 0), None, scale, method, details=False, **kwargs)

    def test_unknown_scale_keeps_pixel_measurements_without_physical_claims(self):
        quality = self.quality()
        self.assertEqual(quality["status"], "supported")
        self.assertNotIn("ridge_band", quality)
        self.assertNotIn("period_mm", quality["ridge"])
        self.assertIn("supported_spacing_px", quality)

    def test_landmark_scales_preserve_support_at_both_sampling_extremes(self):
        original = self.quality()
        fields = ("status", "tested_windows", "candidate_windows", "corroborated_windows",
                  "faint_windows", "sampled_area_fraction", "supported_area_fraction", "supported_spacing_px")
        for scale in (.5, 4, 12, 40, 100):
            with self.subTest(scale=scale):
                estimated = self.quality(scale, "mediapipe_world_landmarks")
                self.assertEqual({k: original[k] for k in fields}, {k: estimated[k] for k in fields})
                self.assertFalse(estimated["ridge_band"]["limits_support"])

    def test_reference_line_can_only_reduce_support_on_mixed_periods(self):
        original = self.quality()
        for scale in (.5, 4, 12, 20, 40, 100):
            with self.subTest(scale=scale):
                measured = self.quality(scale, "reference_line")
                self.assertTrue(measured["ridge_band"]["limits_support"])
                self.assertEqual(measured["tested_windows"], original["tested_windows"])
                for field in ("candidate_windows", "corroborated_windows", "supported_area_fraction"):
                    self.assertLessEqual(measured[field], original[field])
                for patch in measured["patches"]:
                    if "ridge" in patch:
                        self.assertGreaterEqual(patch["ridge"]["period_mm"], .3 - .0001)
                        self.assertLessEqual(patch["ridge"]["period_mm"], .8 + .0001)

    def test_rejected_pattern_keeps_diagnostic_charts_without_ridge_claim(self):
        quality = assess(self.pixels(), (31, 47), None, 100, "reference_line", details=True)
        self.assertEqual(quality["status"], "unconfirmed")
        self.assertEqual(quality["supported_area_fraction"], 0)
        self.assertNotIn("ridge", quality)
        self.assertNotIn("supported_spacing_px", quality)
        self.assertTrue(quality["patches"])
        for patch in quality["patches"]:
            self.assertEqual(patch["status"], "unconfirmed")
            self.assertNotIn("ridge", patch)
            self.assertIn("spectrum", patch)
            self.assertGreaterEqual(patch["x"], 31)
            self.assertGreaterEqual(patch["y"], 47)

    def test_faint_out_of_band_texture_cannot_bypass_the_reference_gate(self):
        pixels = self.pixels(amplitude=1.8)
        original = assess(pixels, (0, 0), None, None, None, details=False)
        self.assertGreater(original["faint_windows"], 0)
        rejected = assess(pixels, (0, 0), None, 100, "reference_line", details=False)
        self.assertEqual(rejected["status"], "unconfirmed")
        self.assertEqual(rejected["faint_windows"], 0)
        self.assertNotIn("ridge", rejected)

    def test_physical_band_reports_full_partial_and_unsearchable_ranges(self):
        full = ridge_band(12)
        self.assertEqual(full["searched_fraction"], 1)
        self.assertEqual(full["searched_period_px"], full["period_px"])
        partial = ridge_band(4)
        self.assertGreater(partial["searched_fraction"], 0)
        self.assertLess(partial["searched_fraction"], 1)
        self.assertEqual(partial["searched_period_px"][0], MIN_PERIOD)
        for scale in (1, 100):
            with self.subTest(scale=scale):
                band = ridge_band(scale)
                self.assertIsNone(band["searched_period_px"])
                self.assertEqual(band["searched_fraction"], 0)
                self.assertAlmostEqual(band["sampling_limit_period_mm"], 2 / scale, places=4)
        self.assertLess(MAX_PERIOD, ridge_band(100)["period_px"][0])


if __name__ == "__main__":
    unittest.main()
