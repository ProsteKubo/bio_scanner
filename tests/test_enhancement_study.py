import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from bio_scanner.enhancement import (
    bilateral_denoise, clahe, fourier_lowpass, gabor_orientation_bank, global_equalization,
    histogram_stretch, hong_phase_mask, lanczos_upscale, median_denoise, morphological_contrast,
    nonlocal_means_denoise, rat_threshold, ridge_local_contrast, ridge_frequency_bandpass, unsharp_mask, wavelet_denoise,
)
from bio_scanner.enhancement_study import run_enhancement_study
from bio_scanner.spectral import assess


def ridge_pixels(shape=(144, 160), period=8):
    y, x = np.indices(shape)
    return np.rint(126 + 30 * np.cos(2 * np.pi * y / period)).astype(np.uint8)


class EnhancementMethodTests(unittest.TestCase):
    def test_local_contrast_removes_shading_and_preserves_ridge_phase(self):
        y, x = np.indices((128, 160))
        signal = np.cos(2 * np.pi * y / 8)
        shaded = np.rint(40 + x + 4 * signal).astype(np.uint8)
        output = ridge_local_contrast(shaded, 8.)
        inner = np.s_[40:-40, 40:-40]
        self.assertGreater(np.corrcoef(signal[inner].ravel(), output[inner].ravel())[0, 1], .99)
        self.assertGreater(output[inner].std(), 15)
        self.assertLess(np.ptp(output[inner].mean(axis=0)), 3)
        self.assertTrue((ridge_local_contrast(np.full_like(shaded, 55), 8.) == 128).all())

    @patch("bio_scanner.enhancement_study.MAX_ANALYSIS_SIDE", 120)
    @patch("bio_scanner.enhancement_study.score_nfiq2")
    def test_reduced_study_compares_the_same_grid_and_physical_extent(self, engine):
        source = Image.fromarray(ridge_pixels())
        engine.return_value = {"status": "scored", "score": 12}
        study = run_enhancement_study(source, {"status": "scored", "score": 62, "capture": "contact_scan"},
                                      465., "reference_line")
        self.assertEqual(study["source_nfiq2"]["score"], 12)
        self.assertGreater(engine.call_count, 1)
        for call in engine.call_args_list:
            self.assertEqual(call.args[0].size, tuple(study["analysis_size_px"]))
            self.assertEqual(call.args[1:], (465., "reference_line"))
            self.assertEqual(call.kwargs, {"capture": "contact_scan", "native_size": source.size})

    def test_course_and_baseline_filters_keep_the_source_raster_shape(self):
        source = ridge_pixels()
        period = 8.
        angle = 0.
        methods = (
            histogram_stretch(source),
            global_equalization(source),
            clahe(source, 2., 8),
            morphological_contrast(source, period),
            median_denoise(source),
            bilateral_denoise(source),
            wavelet_denoise(source),
            gabor_orientation_bank(source),
            fourier_lowpass(source, .18),
            fourier_lowpass(source, .18, order=2),
            ridge_frequency_bandpass(source, 1 / period),
            hong_phase_mask(source, angle, period),
            rat_threshold(source),
            nonlocal_means_denoise(source),
            unsharp_mask(source),
        )
        for output in methods:
            with self.subTest(shape=output.shape, dtype=output.dtype):
                self.assertEqual(output.shape, source.shape)
                self.assertEqual(output.dtype, np.uint8)
        self.assertEqual(set(np.unique(rat_threshold(source))), {0, 255})
        self.assertEqual(lanczos_upscale(source).shape, (source.shape[0] * 2, source.shape[1] * 2))

    def test_flat_input_is_not_changed_into_supported_ridges_by_the_spectral_gate(self):
        source = np.full((96, 104), 128, dtype=np.uint8)
        baseline = {"status": "scored", "scale_method": "reference_line"}
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "fsrcnn_x2.onnx"
            model.touch()
            with (
                patch("bio_scanner.enhancement_study.enhancement_model_path", return_value=model),
                patch("bio_scanner.enhancement_study.fsrcnn_upscale", side_effect=lambda image, _path: image),
                patch("bio_scanner.enhancement_study.score_nfiq2") as score,
            ):
                study = run_enhancement_study(Image.fromarray(source), baseline, 500., "reference_line")
        self.assertEqual(study["method_count"], 24)
        self.assertEqual(study["source_quality"]["status"], "unconfirmed")
        self.assertEqual(study["source_quality"]["supported_area_fraction"], 0)
        self.assertEqual(study["methods"][0]["id"], "lighting-stack")
        self.assertEqual(study["methods"][-1]["comparison"]["preservation"], "not-comparable")
        self.assertTrue(all(
            row.get("nfiq2", {}).get("status") != "scored"
            for row in study["methods"]
        ))
        score.assert_not_called()

    def test_same_scale_variants_are_not_scored_without_a_valid_source_scale(self):
        source = ridge_pixels()
        baseline = {"status": "needs_scale"}
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "fsrcnn_x2.onnx"
            model.touch()
            with (
                patch("bio_scanner.enhancement_study.enhancement_model_path", return_value=model),
                patch("bio_scanner.enhancement_study.fsrcnn_upscale", side_effect=lambda image, _path: image),
                patch("bio_scanner.enhancement_study.score_nfiq2") as score,
            ):
                study = run_enhancement_study(Image.fromarray(source), baseline, None, None)
        same_scale = [
            method for method in study["methods"]
            if method["status"] == "ready" and method["scale_kind"] == "same-scale"
        ]
        self.assertTrue(same_scale)
        self.assertTrue(all(
            method["nfiq2"]["status"] == "not-scored"
            and method["nfiq2"]["reason"] == "No valid source scale was available."
            for method in same_scale
        ))
        score.assert_not_called()

    def test_source_supported_spacing_scores_every_same_scale_variant(self):
        source = ridge_pixels()
        quality = assess(source, (0, 0), None, None, None, details=False)
        self.assertEqual(quality["status"], "supported")
        baseline = {"status": "scored", "scale_method": "reference_line"}
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "fsrcnn_x2.onnx"
            model.touch()
            with (
                patch("bio_scanner.enhancement_study.enhancement_model_path", return_value=model),
                patch(
                    "bio_scanner.enhancement_study.fsrcnn_upscale",
                    side_effect=lambda image, _path: lanczos_upscale(image),
                ),
                patch("bio_scanner.enhancement_study.score_nfiq2", return_value={"status": "scored", "score": 50}) as score,
            ):
                study = run_enhancement_study(Image.fromarray(source), baseline, 500., "reference_line")
        by_id = {method["id"]: method for method in study["methods"]}
        self.assertEqual(by_id["gabor-source"]["status"], "ready")
        self.assertIn(by_id["gabor-source"]["comparison"]["preservation"],
                      {"source-consistent", "partial", "not-preserved"})
        self.assertEqual(by_id["fsrcnn-upscale"]["comparison"]["preservation"], "not-comparable")
        same_scale = [
            method for method in study["methods"]
            if method["status"] == "ready" and method["scale_kind"] == "same-scale"
        ]
        self.assertTrue(all(method["nfiq2"]["status"] == "scored" for method in same_scale))
        self.assertEqual(score.call_count, len(same_scale))


if __name__ == "__main__":
    unittest.main()
