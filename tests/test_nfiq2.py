from io import BytesIO
import unittest
from subprocess import CompletedProcess
from threading import Event
from unittest.mock import patch

from PIL import Image, ImageCms

from bio_scanner.nfiq2 import score, score_photo
from bio_scanner.nfiq_search import Crop, search
from bio_scanner.pipeline import Box, inspect_pad, score_fingertip
from bio_scanner.web import inspect_uploaded_candidate


class Nfiq2Tests(unittest.TestCase):
    @patch("bio_scanner.nfiq2.run")
    def test_missing_scale_and_out_of_range_inputs_skip_engine(self, run):
        raster = Image.new("L", (160, 240))
        self.assertEqual(score(raster, None, None)["status"], "needs_scale")
        self.assertEqual(score(raster, 500_000, "reference_line")["status"], "too_small")
        self.assertEqual(score(raster, 75, "reference_line")["status"], "too_large")
        run.assert_not_called()

    @patch("bio_scanner.nfiq2.which", return_value="/usr/local/bin/nfiq2")
    @patch("bio_scanner.nfiq2.run")
    def test_declared_scale_controls_grayscale_raster_and_zero_is_a_valid_score(self, run, _which):
        image = Image.new("RGB", (150, 120))
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        image.info["icc_profile"] = profile

        def score_input(command, **options):
            self.assertEqual(command[:2], ["/usr/local/bin/nfiq2", "-v"])
            with Image.open(command[-1]) as raster:
                self.assertEqual(raster.mode, "L")
                self.assertEqual(raster.size, expected_size)
                self.assertNotIn("icc_profile", raster.info)
                self.assertAlmostEqual(raster.info["dpi"][0], 500, places=1)
            return CompletedProcess(command, 0, stdout="Filename,QualityScore,OptionalError,FingerJetFX_MinutiaeCount\ninput,0,NA,6\n")

        run.side_effect = score_input
        for ppi, expected_size, resampling in ((500, (150, 120), "native"), (250, (300, 240), "upsampled")):
            with self.subTest(ppi=ppi):
                result = score(image, ppi, "reference_line")
                self.assertEqual(result["status"], "scored")
                self.assertEqual(result["score"], 0)
                self.assertEqual(result["fingerjet_minutiae"], 6)
                self.assertEqual(result["resampling"], resampling)
                self.assertTrue(result["experimental"])
        self.assertEqual(image.info["icc_profile"], profile)

    @patch("bio_scanner.pipeline.score_nfiq2", return_value={})
    def test_photo_selection_ignores_print_dpi_metadata(self, engine):
        image = Image.new("RGB", (96, 96))
        image.info["dpi"] = (500, 500)
        photo = inspect_pad(image, (0, 0, 1, 1))["nfiq2"]
        self.assertEqual(photo["status"], "needs_scale")
        engine.assert_not_called()
        inspect_pad(image, (0, 0, 1, 1), contact_scan=True)
        self.assertEqual(engine.call_args.args[1:], (500, "scan_metadata"))

    @patch("bio_scanner.pipeline.score_photo")
    def test_alignment_outside_the_photo_cannot_reach_the_engine(self, engine):
        region = {"alignment": {"width": 200, "height": 200, "to_source": (1, 0, -1, 0, 1, 0)}}
        image = Image.new("RGB", (300, 300))
        self.assertEqual(score_fingertip(image, Box(0, 0, 300, 300), region, 500, "reference_line")["status"],
                         "clipped")
        engine.assert_not_called()

    @patch("bio_scanner.nfiq2.which", return_value="/usr/local/bin/nfiq2")
    @patch("bio_scanner.nfiq2.run")
    def test_estimated_spacing_keeps_both_photo_variants_and_unknown_physical_scale(self, run, _which):
        rejection = "Filename,QualityScore,OptionalError\ninput,NA,Insufficient fingerprint area\n"
        success = "Filename,QualityScore,OptionalError\ninput,41,NA\n"
        bad = CompletedProcess([], 0, stdout=rejection)
        run.side_effect = [bad, CompletedProcess([], 0, stdout=success), bad, bad, bad, bad]
        image = Image.new("L", (150, 150))
        spectral = {"supported_spacing_px": {"median": 5, "p25": 4.9, "p75": 5.1}, "supported_area_fraction": .2}
        result = score_photo(image, spectral)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["lighting_corrected"]["score"], 41)
        self.assertEqual(result["input_size_px"], [300, 300])
        self.assertEqual(result["lighting_corrected"]["input_size_px"], [300, 300])
        self.assertIsNone(result["source_ppi"])
        self.assertEqual(result["implied_source_ppi"], 250)
        self.assertEqual(result["local_contrast"]["input_size_px"], [300, 300])
        measured = score_photo(image, spectral, 500, "reference_line")
        self.assertEqual(measured["status"], "rejected")
        self.assertEqual(measured["input_size_px"], [150, 150])
        self.assertEqual(measured["source_ppi"], 500)
        self.assertEqual(run.call_count, 6)

    @patch("bio_scanner.nfiq_search.score")
    @patch("bio_scanner.nfiq_search.assess")
    def test_variant_search_recovers_edge_crop_and_keeps_the_highest_score(self, assess, engine):
        assess.return_value = {"supported_spacing_px": {"median": 5}, "supported_area_fraction": .2}

        def scored(raster, ppi, method, *, capture, native_size):
            value = round(ppi / 10)
            return {"status": "scored", "score": value, "input_size_px": list(raster.size)}

        engine.side_effect = scored
        image = Image.new("RGB", (180, 190), "white")
        seed = Crop(25, 50, 76, 83, 20)
        result = search(image, seed)
        attempts = result["attempts"]
        self.assertGreater(len(attempts), 20)
        self.assertEqual(result["best"]["score"], max(row["score"] for row in attempts))
        self.assertTrue(attempts[0]["edge_adjusted"])
        self.assertEqual({row["target_ridge_period_px"] for row in attempts}, {8, 10, 12})
        self.assertEqual(
            {row["rotation_delta_deg"] for row in attempts if row["crop"].startswith("Rotate")},
            {-25, -12, 12, 25},
        )
        self.assertIn("angle_deg", result["best"]["source_crop"])
        for x, y in result["best"]["polygon"]:
            self.assertTrue(-1e-8 <= x <= image.width + 1e-8 and -1e-8 <= y <= image.height + 1e-8)

    @patch("bio_scanner.web.inspect_pad", return_value={"nfiq2": {"status": "needs_scale"}})
    def test_selected_search_crop_is_rotated_and_used_for_downstream_inspection(self, inspect):
        image = Image.new("RGB", (200, 200), "white")
        encoded = BytesIO()
        image.save(encoded, format="PNG")

        result = inspect_uploaded_candidate(encoded.getvalue(), "100,100,80,40,90")

        args = inspect.call_args.args
        inspected_image, crop = args[:2]
        kwargs = inspect.call_args.kwargs
        self.assertEqual(inspected_image.size, (80, 40))
        self.assertEqual(crop, (0, 0, 1, 1))
        self.assertFalse(kwargs["contact_scan"])
        self.assertEqual(result["selected_source_crop"]["angle_deg"], 90)
        self.assertEqual(len(result["selected_source_crop"]["polygon"]), 4)

    @patch("bio_scanner.nfiq_search.score")
    @patch("bio_scanner.nfiq_search.assess")
    def test_variant_search_stops_after_disconnect(self, assess, engine):
        cancelled = Event()
        assess.return_value = {"supported_area_fraction": 0}

        def disconnect(*args, **kwargs):
            cancelled.set()
            return {"status": "rejected"}

        engine.side_effect = disconnect
        image = Image.new("RGB", (180, 190))
        result = search(image, Crop(90, 95, 100, 100, 0), 500, "reference_line", cancelled=cancelled)
        self.assertEqual(len(result["attempts"]), 1)
        assess.assert_called_once()
        engine.assert_called_once()
