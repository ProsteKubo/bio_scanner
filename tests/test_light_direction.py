import unittest

import numpy as np

from bio_scanner.enhancement import lighting_stages, ridge_local_contrast, unsharp_mask
from bio_scanner.enhancement_study import _iter_variants
from bio_scanner.light_direction_audit import angle_sweep, crop_trial, reference_setup


class LightDirectionTests(unittest.TestCase):
    def test_equal_exposure_model_resolves_azimuth(self):
        trials = {(r["tilt_from_surface_normal_deg"], r["azimuth_from_across_ridges_deg"]):
                  r["fundamental_amplitude_gray_levels"] for r in angle_sweep()}
        self.assertEqual(trials[0, 0], trials[0, 90])
        self.assertLess(trials[60, 90], 1)
        self.assertGreater(trials[60, 0], trials[40, 0])
        self.assertGreater(trials[40, 0], trials[40, 45])

    def test_inspector_uses_the_two_ordered_sharpening_branches(self):
        pixels = np.random.default_rng(2).integers(0, 256, size=(64, 80), dtype=np.uint8)
        variants = _iter_variants(pixels, (0., 8.), 6.)
        first = {key: raster for key, raster, _ in (next(variants) for _ in range(4))}
        np.testing.assert_array_equal(first["lighting-before-sharpen"], lighting_stages(pixels)["local_contrast"])
        np.testing.assert_array_equal(first["sharpen-then-ridge"], ridge_local_contrast(unsharp_mask(pixels), 6.))

    def test_flat_capture_cannot_supply_a_scoring_scale(self):
        source = np.full((96, 96), 255, np.uint8)
        trial = crop_trial(source, *reference_setup(source))
        self.assertEqual(trial["clipped_fraction"], 1)
        self.assertNotIn("sharpen_then_ridge_contrast", trial["methods"])
        self.assertTrue(all(v["status"] == "needs_scale" for v in trial["methods"].values()))
