import base64
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException, Request
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from bio_scanner.detection import DetectionProfile, DetectedHand, MediaPipeDetector
from bio_scanner.enhancement import lighting_stages
from bio_scanner.evaluate_hagrid import compare_boxes, evaluate
from bio_scanner.fingertips import ridge_evidence
from bio_scanner.hand_pose import HandPose, HandPoseRefiner
from bio_scanner.partial_fingers import FingerCap, finger_caps, foreground, ridge_texture_patches, texture_crop_geometry
from bio_scanner.pipeline import ScaleEstimate, analyze_image, inspect_pad, load_image, parse_crop
from bio_scanner.regions import extract_region
from bio_scanner.texture import scan_texture
from bio_scanner.web import create_app, uploaded_image


POINTS = (
    (0.50, 0.80), (0.43, 0.71), (0.37, 0.65), (0.32, 0.59), (0.29, 0.54),
    (0.40, 0.48), (0.39, 0.38), (0.38, 0.30), (0.37, 0.24), (0.50, 0.44),
    (0.50, 0.32), (0.50, 0.23), (0.50, 0.16), (0.58, 0.46), (0.60, 0.35),
    (0.61, 0.27), (0.63, 0.23), (0.66, 0.51), (0.69, 0.42), (0.71, 0.36),
    (0.73, 0.32),
)


class FixedDetector:
    def __init__(self, *hands: DetectedHand):
        self.hands = list(hands)
        self.size = None

    def detect(self, image: Image.Image) -> list[DetectedHand]:
        self.size = image.size
        return self.hands


def textured_image() -> Image.Image:
    return Image.effect_noise((400, 300), 18).convert("RGB")


def busy_background_fingers(*, ridges: bool) -> Image.Image:
    width, height = 520, 470
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    colors = ((40, 80, 150), (80, 150, 210), (200, 200, 200), (20, 140, 40))
    for (row, column), color in zip(((0, 0), (0, 1), (1, 0), (1, 1)), colors, strict=True):
        draw.rectangle(
            (column * width // 2, row * height // 2,
             (column + 1) * width // 2 - 1, (row + 1) * height // 2 - 1),
            fill=color,
        )
    skin = (179, 125, 98)
    draw.rounded_rectangle((124, 64, 218, 492), radius=46, fill=skin)
    draw.rounded_rectangle((246, 116, 346, 492), radius=50, fill=skin)
    draw.rectangle((124, 300, 346, 490), fill=skin)
    if ridges:
        y, x = np.indices((height, width))
        pad = (y >= 92) & (y < 136) & (x >= 148) & (x < 193)
        pixels = np.asarray(image).copy()
        variation = (20 * np.cos(y[pad] * 2 * np.pi / 6)).astype(np.int16)
        pixels[pad] = np.clip(pixels[pad].astype(np.int16) + variation[:, None], 0, 255)
        image = Image.fromarray(pixels)
    return image


def contained_finger_texture(*, ridges: bool, horizontal: bool = False) -> Image.Image:
    width, height = 520, 470
    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    colors = ((40, 80, 150), (80, 150, 210), (200, 200, 200), (20, 140, 40))
    for (row, column), color in zip(((0, 0), (0, 1), (1, 0), (1, 1)), colors, strict=True):
        draw.rectangle(
            (column * width // 2, row * height // 2,
             (column + 1) * width // 2 - 1, (row + 1) * height // 2 - 1),
            fill=color,
        )
    finger = (60, 150, 460, 330) if horizontal else (170, 70, 350, 430)
    draw.rounded_rectangle(finger, radius=90 if horizontal else 80, fill=(179, 125, 98))
    # A textured red fabric control also passes the broad foreground-color mask.
    draw.rectangle((20, 210, 120, 400), fill=(200, 123, 139))
    y, x = np.indices((height, width))
    pixels = np.asarray(image).copy()
    fabric = (y >= 245) & (y < 345) & (x >= 25) & (x < 115)
    fabric_variation = (20 * np.cos(y[fabric] * 2 * np.pi / 6)).astype(np.int16)
    pixels[fabric] = np.clip(pixels[fabric].astype(np.int16) + fabric_variation[:, None], 0, 255)
    if ridges:
        pad = (y >= 195) & (y < 285) & (x >= 215) & (x < 305) if horizontal else (
            (y >= 155) & (y < 245) & (x >= 220) & (x < 310)
        )
        variation = (20 * np.cos(y[pad] * 2 * np.pi / 6)).astype(np.int16)
        pixels[pad] = np.clip(pixels[pad].astype(np.int16) + variation[:, None], 0, 255)
    return Image.fromarray(pixels)


def touching_finger_texture() -> Image.Image:
    image = Image.new("RGB", (520, 470), (80, 120, 180))
    draw = ImageDraw.Draw(image)
    skin = (179, 125, 98)
    draw.rounded_rectangle((170, 55, 280, 430), radius=55, fill=skin)
    draw.rounded_rectangle((260, 100, 370, 430), radius=55, fill=skin)
    draw.rectangle((170, 300, 370, 430), fill=skin)
    y, x = np.indices((470, 520))
    pad = (y >= 130) & (y < 220) & (x >= 180) & (x < 270)
    pixels = np.asarray(image).copy()
    variation = (20 * np.cos(y[pad] * 2 * np.pi / 6)).astype(np.int16)
    pixels[pad] = np.clip(pixels[pad].astype(np.int16) + variation[:, None], 0, 255)
    return Image.fromarray(pixels)


class WebStartupTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_model_fails_at_startup(self):
        app = create_app()
        with tempfile.TemporaryDirectory() as temp:
            missing = Path(temp) / "missing.task"
            with patch("bio_scanner.web.model_path", return_value=missing):
                with self.assertRaisesRegex(FileNotFoundError, "Hand model missing"):
                    async with app.router.lifespan_context(app):
                        self.fail("The app started without a detector.")


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_switching_photos_during_upload_cancels_without_a_server_error(self):
        async def receive():
            return {"type": "http.disconnect"}

        request = Request({"type": "http", "headers": []}, receive)
        with self.assertRaises(HTTPException) as error:
            async with uploaded_image(request):
                self.fail("Disconnected upload reached image analysis")
        self.assertEqual(error.exception.status_code, 499)

    async def test_upload_at_limit_remains_readable_until_request_finishes(self):
        encoded = BytesIO()
        Image.new("RGB", (32, 24)).save(encoded, "PNG")
        data = encoded.getvalue()
        chunks = iter((data[:16], data[16:]))

        async def receive():
            body = next(chunks)
            return {"type": "http.request", "body": body, "more_body": len(body) == 16}

        request = Request({"type": "http", "headers": []}, receive)
        with patch("bio_scanner.web.MAX_IMAGE_BYTES", len(data)):
            async with uploaded_image(request) as buffered:
                self.assertEqual(load_image(buffered).size, (32, 24))
        self.assertTrue(buffered.closed)

    async def test_upload_rejects_oversize_with_or_without_length(self):
        for headers in ([], [(b"content-length", b"12")]):
            with self.subTest(headers=headers):
                async def receive():
                    self.assertFalse(headers, "A declared oversized upload should be rejected before reading.")
                    return {"type": "http.request", "body": b"123456789012", "more_body": False}

                request = Request({"type": "http", "headers": headers}, receive)
                with patch("bio_scanner.web.MAX_IMAGE_BYTES", 10), self.assertRaises(HTTPException) as error:
                    async with uploaded_image(request):
                        self.fail("An oversized upload was accepted.")
                self.assertEqual(error.exception.status_code, 413)


class DetectionStageTests(unittest.TestCase):
    def test_balanced_detection_uses_focused_tiles_then_full_frame_after_standard_misses(self):
        image = Image.new("RGB", (200, 200))
        hand = DetectedHand(POINTS)
        detector = object.__new__(MediaPipeDetector)
        detector.profile = DetectionProfile(0.2, 0.5, tiled=True)
        detector._max_hands = 4
        detector.detect_view = Mock(return_value=[])
        detector.detect_tiles = Mock()
        detector.detect_view_fallback = Mock(return_value=[hand])

        result = detector.detect(image)

        detector.detect_view_fallback.assert_called_once_with(image)
        focused_tiles = detector.detect_tiles.call_args_list[-1]
        self.assertTrue(focused_tiles.kwargs["relaxed"])
        self.assertEqual(len(focused_tiles.args[1]), 4)
        self.assertEqual(focused_tiles.args[1][0], (20, 60, 156, 168, "focused tile"))
        self.assertEqual([candidate.source for candidate in result], ["Relaxed full frame"])

    def test_relaxed_tile_detection_maps_landmarks_to_the_full_image(self):
        image = Image.new("RGB", (200, 200))
        hand = DetectedHand(POINTS)
        detector = object.__new__(MediaPipeDetector)
        detector._max_hands = 4
        detector.detect_view = Mock()
        detector.detect_view_fallback = Mock(return_value=[hand])
        found = []

        detector.detect_tiles(image, [(20, 60, 156, 168, "focused tile")], found, relaxed=True)

        detector.detect_view.assert_not_called()
        detector.detect_view_fallback.assert_called_once()
        self.assertEqual(found[0].source, "Relaxed focused tile")
        self.assertAlmostEqual(found[0].landmarks[0][0], 0.44)
        self.assertAlmostEqual(found[0].landmarks[0][1], 0.732)

    def test_relaxed_detection_drops_a_skeleton_with_all_fingers_on_one_digit(self):
        # The 0.10-confidence model can stack every finger chain on one digit (seen on a monochrome palm).
        collapsed = list(POINTS)
        for level in ((5, 9, 13, 17), (6, 10, 14, 18), (7, 11, 15, 19), (8, 12, 16, 20)):
            for index in level:
                collapsed[index] = (POINTS[level[0]][0] + .004 * (index % 4), POINTS[level[0]][1])
        image = Image.new("RGB", (200, 200))
        detector = object.__new__(MediaPipeDetector)
        detector.profile = DetectionProfile(0.2, 0.5, tiled=True)
        detector._max_hands = 4
        detector.detect_view = Mock(return_value=[])
        detector.detect_view_fallback = Mock(return_value=[DetectedHand(tuple(collapsed))])

        self.assertEqual(detector.detect(image), [])

        # A normal hand from the same relaxed pass is kept.
        detector.detect_view_fallback = Mock(return_value=[DetectedHand(POINTS)])
        kept = detector.detect(image)
        self.assertTrue(kept)
        self.assertTrue(all(hand.source.startswith("Relaxed") for hand in kept))

    def test_balanced_detection_does_not_run_relaxed_fallback_after_a_match(self):
        image = Image.new("RGB", (200, 200))
        hand = DetectedHand(POINTS)
        detector = object.__new__(MediaPipeDetector)
        detector.profile = DetectionProfile(0.2, 0.5, tiled=True)
        detector._max_hands = 4
        detector.detect_view = Mock(return_value=[hand])
        detector.detect_tiles = Mock()
        detector.detect_view_fallback = Mock()

        result = detector.detect(image)

        detector.detect_view_fallback.assert_not_called()
        self.assertEqual(result, [hand])

    def test_spectral_quality_recovers_a_known_period_and_calibrated_frequency(self):
        y, _ = np.indices((102, 116))
        pixels = (135 + 24 * np.cos(2 * np.pi * y / 6)).astype(np.uint8)
        image = Image.fromarray(pixels)
        calibration = ScaleEstimate.from_reference_line(120, 10)
        crop = (.1, .1, .9, .9)
        texture = inspect_pad(image, crop, calibration)["texture"]
        quality = texture["spectral_quality"]
        self.assertEqual(quality["status"], "supported")
        self.assertEqual(quality["scale_method"], "reference_line")
        self.assertGreater(quality["supported_area_fraction"], .5)
        ridge = quality["ridge"]
        self.assertAlmostEqual(ridge["frequency_cycles_per_px"], 1 / 6, delta=.025)
        self.assertAlmostEqual(ridge["frequency_cycles_per_mm"], 2, delta=.3)
        self.assertAlmostEqual(ridge["period_mm"], .5, delta=.06)
        self.assertAlmostEqual(ridge["direction_deg"], 0, delta=.1)
        patch = quality["patches"][0]
        spectrum = patch["spectrum"]
        self.assertEqual(len(base64.b64decode(spectrum["log_power"])), spectrum["size_px"]**2)
        original = pixels[patch["y"]:patch["y"] + patch["size_px"], patch["x"]:patch["x"] + patch["size_px"]]
        self.assertEqual(base64.b64decode(patch["gray_pixels"]), original.tobytes())
        self.assertEqual(patch["agreeing_transects"], 5)
        self.assertGreater(spectrum["ridge_band_power_fraction"], .9)
        self.assertAlmostEqual(quality["supported_spacing_px"]["median"], 6, delta=.1)

    def test_spectral_support_follows_the_scale_and_states_the_sampling_limit(self):
        y, _ = np.indices((102, 116))
        image = Image.fromarray((135 + 24 * np.cos(2 * np.pi * y / 6)).astype(np.uint8))

        def quality(pixels_per_mm: float, scale_method: str = "reference_line") -> dict:
            texture = scan_texture(
                image, include_spectrum=True, pixels_per_mm=pixels_per_mm, scale_method=scale_method,
                spectral_details=False,
            )
            return texture["spectral_quality"]

        ridges = quality(12)

        self.assertEqual(ridges["status"], "supported")
        self.assertEqual(ridges["ridge_band"]["period_px"], [3.6, 9.6])
        self.assertEqual(ridges["ridge_band"]["searched_fraction"], 1)
        self.assertAlmostEqual(ridges["ridge_band"]["sampling_limit_period_mm"], 1 / 6, places=3)

        # The same 6 px repeat is 0.15 mm or 1.5 mm at these scales, neither of which is a ridge spacing.
        for pixels_per_mm in (40, 4):
            other = quality(pixels_per_mm)

            self.assertEqual(other["status"], "unconfirmed")
            self.assertNotIn("ridge", other)

        self.assertLess(quality(4)["ridge_band"]["searched_fraction"], 1)

        # A landmark estimate reports the band and rejects nothing.
        estimated = quality(40, "mediapipe_world_landmarks")

        self.assertEqual(estimated["status"], "supported")
        self.assertFalse(estimated["ridge_band"]["limits_support"])
        self.assertEqual(estimated["ridge_band"]["period_px"], [12, 32])

        coarse = quality(3)

        self.assertEqual(coarse["status"], "unconfirmed")
        self.assertIsNone(coarse["ridge_band"]["searched_period_px"])
        self.assertEqual(coarse["ridge_band"]["pixels_per_typical_ridge"], 1.35)

    def test_faint_native_repetition_remains_reviewable_without_full_support(self):
        y, _ = np.indices((90, 95))
        pixels = np.rint(110 + 1.8 * np.cos(2 * np.pi * y / 6)).astype(np.uint8)
        quality = scan_texture(Image.fromarray(pixels), include_spectrum=True)["spectral_quality"]
        self.assertEqual(quality["status"], "faint")
        self.assertGreater(quality["faint_windows"], 0)
        self.assertEqual(quality["supported_area_fraction"], 0)
        self.assertAlmostEqual(quality["ridge"]["period_px"], 6, delta=.2)
        self.assertNotIn("ridge_preview_pixels", quality["patches"][0])

    def test_lighting_stack_lifts_shadows_without_tiling_a_flat_crop(self):
        pixels = np.full((96, 128), 33, dtype=np.uint8)
        stages = lighting_stages(pixels)
        for stage in stages.values():
            self.assertEqual(stage.shape, pixels.shape)
            self.assertEqual(stage.dtype, pixels.dtype)
            self.assertGreater(stage.min(), pixels.max())
            self.assertEqual(stage.min(), stage.max())

    def test_spectrum_does_not_assign_an_unsupported_ridge_frequency(self):
        pixels = np.full((72, 80), 100, dtype=np.uint8)
        pixels[:, 40:] = 180
        texture = scan_texture(Image.fromarray(pixels), include_spectrum=True)
        quality = texture["spectral_quality"]
        self.assertEqual(quality["status"], "unconfirmed")
        self.assertEqual(quality["corroborated_windows"], 0)
        self.assertIsNone(quality["pixels_per_mm"])
        self.assertNotIn("ridge", quality)
        self.assertIn("spectrum", quality["patches"][0])

    def test_spectral_review_covers_coarse_local_ridges_without_counting_empty_background(self):
        y, x = np.indices((172, 205))
        region = (x >= 30) & (x < 153) & (y >= 21) & (y < 144)
        signal = 142 + .04 * x + 28 * np.cos(2 * np.pi * (.6 * x + .8 * y) / 14.3)
        image = Image.fromarray(np.where(region, signal, 142 + .04 * x).astype(np.uint8))
        quality = scan_texture(image, (10, 20), include_spectrum=True)["spectral_quality"]
        self.assertEqual(quality["status"], "supported")
        self.assertAlmostEqual(quality["ridge"]["period_px"], 14.3, delta=.5)
        self.assertGreater(quality["supported_area_fraction"], .12)
        self.assertLess(quality["supported_area_fraction"], .52)
        patch = quality["patches"][0]
        self.assertLess(patch["x"], 150)
        self.assertGreater(patch["x"], 20)
        self.assertTrue(any(item["status"] == "unconfirmed" for item in quality["patches"]))

    def test_visible_fingers_are_recovered_without_a_palm_and_keep_source_coordinates(self):
        image = Image.new("RGB", (260, 235), (238, 239, 241))
        draw = ImageDraw.Draw(image)
        skin = (179, 125, 98)
        draw.rounded_rectangle((62, 32, 109, 246), radius=23, fill=skin)
        draw.rounded_rectangle((123, 58, 173, 246), radius=25, fill=skin)
        draw.rectangle((62, 150, 173, 245), fill=skin)
        crop = parse_crop("0.15,0.06,0.82,0.88")
        result = analyze_image(image, FixedDetector(), crop, previews=True)
        self.assertEqual(result["hands"], [])
        candidates = sorted(result["partial_fingertips"], key=lambda region: region["tip_position"]["x"])
        self.assertEqual(len(candidates), 2)
        for region, (x, y) in zip(candidates, ((85, 32), (148, 58)), strict=True):
            self.assertAlmostEqual(region["tip_position"]["x"], x, delta=8)
            self.assertAlmostEqual(region["tip_position"]["y"], y, delta=8)
            self.assertIn("preview", region["source_crop"])
            self.assertIn("partial_surface_unverified", region["reasons"])
            self.assertNotIn("normalization", region)

    def test_partial_finger_recovery_rejects_a_clipped_shaft_and_flat_frame(self):
        image = Image.new("RGB", (200, 200), (238, 239, 241))
        ImageDraw.Draw(image).rectangle((70, 0, 118, 199), fill=(179, 125, 98))
        for frame in (image, Image.new("RGB", image.size, (179, 125, 98))):
            self.assertEqual(analyze_image(frame, FixedDetector(), previews=True)["partial_fingertips"], [])

    def test_full_frame_partial_recovery_uses_ridges_when_background_is_not_uniform(self):
        no_ridges = analyze_image(busy_background_fingers(ridges=False), FixedDetector())
        self.assertEqual(no_ridges["partial_fingertips"], [])

        result = analyze_image(busy_background_fingers(ridges=True), FixedDetector())
        self.assertEqual(result["hands"], [])
        self.assertEqual(len(result["partial_fingertips"]), 1)
        self.assertAlmostEqual(result["partial_fingertips"][0]["tip_position"]["x"], 170.46, delta=2)
        self.assertAlmostEqual(result["partial_fingertips"][0]["tip_position"]["y"], 69.32, delta=2)

    def test_texture_recovery_finds_a_contained_pad_but_rejects_textured_fabric(self):
        no_ridges = analyze_image(contained_finger_texture(ridges=False), FixedDetector())
        self.assertEqual(no_ridges["partial_fingertips"], [])

        image = contained_finger_texture(ridges=True)
        patches = ridge_texture_patches(image)
        result = analyze_image(image, FixedDetector())
        self.assertEqual(result["hands"], [])
        self.assertEqual(len(result["partial_fingertips"]), 1)
        candidate = result["partial_fingertips"][0]
        self.assertIsNone(result["scale_calibration"])
        self.assertNotIn("physical_size_mm", candidate)
        self.assertEqual(candidate["location_source"], "Ridge texture")
        self.assertIn("finger_shape_unverified", candidate["reasons"])
        self.assertNotIn("normalization", candidate)
        self.assertGreater(candidate["height_px"], candidate["width_px"])
        self.assertAlmostEqual(candidate["tip_position"]["x"], patches[0].center[0])
        self.assertAlmostEqual(candidate["tip_position"]["y"], patches[0].center[1])

    def test_texture_candidate_axis_follows_finger_shape_not_ridge_direction(self):
        image = contained_finger_texture(ridges=True, horizontal=True)
        patches = ridge_texture_patches(image)
        self.assertTrue(patches)

        result = analyze_image(image, FixedDetector())
        self.assertEqual(len(result["partial_fingertips"]), 1)
        candidate = result["partial_fingertips"][0]
        start, end = candidate["polygon"][0], candidate["polygon"][3]
        self.assertGreater(abs(end["x"] - start["x"]), abs(end["y"] - start["y"]))
        self.assertGreater(candidate["height_px"], candidate["width_px"])

    def test_texture_crop_width_stays_near_local_thickness_when_fingers_touch(self):
        image = touching_finger_texture()
        patches = ridge_texture_patches(image)
        self.assertTrue(patches)

        mask, _ = foreground(image)
        center = np.rint(patches[0].center).astype(int)
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        _, _, width, _ = texture_crop_geometry(image, patches[0])

        self.assertLessEqual(width, 2 * distance[center[1], center[0]] + patches[0].size)
        result = analyze_image(image, FixedDetector())
        self.assertEqual(len(result["partial_fingertips"]), 1)
        self.assertLess(result["partial_fingertips"][0]["width_px"], 150)

    def test_scale_calibration_reports_source_pixel_counts_and_physical_dimensions(self):
        image = contained_finger_texture(ridges=True)
        calibration = ScaleEstimate.from_reference_line(length_px=80, length_mm=10)
        result = analyze_image(image, FixedDetector(), scale_calibration=calibration)

        self.assertEqual(result["image"]["pixel_count"], image.width * image.height)
        self.assertEqual(result["scale_calibration"]["pixels_per_mm"], 8)
        region = result["partial_fingertips"][0]
        self.assertEqual(region["source_pixel_area_px2"], round(region["width_px"] * region["height_px"]))
        self.assertEqual(region["alignment"]["pixel_count"],
                         region["alignment"]["width"] * region["alignment"]["height"])
        physical = region["physical_size_mm"]
        self.assertEqual(physical["method"], "reference_line")
        self.assertAlmostEqual(physical["width_mm"], region["width_px"] / 8, places=2)
        self.assertAlmostEqual(physical["height_mm"], region["height_px"] / 8, places=2)
        measured = region["quality_area"]
        self.assertEqual(measured["pixel_area_px2"], round(measured["width_px"] * measured["height_px"]))
        self.assertAlmostEqual(measured["physical_size_mm"]["area_mm2"],
                               measured["pixel_area_px2"] / 64, delta=0.02)

    def test_scale_calibration_rejects_nonpositive_or_nonfinite_reference_lengths(self):
        for pixels, millimeters in ((0, 10), (10, 0), (float("nan"), 10), (10, float("inf"))):
            with self.subTest(pixels=pixels, millimeters=millimeters), self.assertRaises(ValueError):
                ScaleEstimate.from_reference_line(pixels, millimeters)

    def test_world_landmarks_provide_an_uncalibrated_scale_fallback_per_hand(self):
        image = Image.effect_noise((400, 400), 18).convert("RGB")
        world = tuple((x * 0.1, y * 0.1, 0) for x, y in POINTS)
        hand = DetectedHand(POINTS, "Right", world_landmarks=world)

        result = analyze_image(image, FixedDetector(hand))
        estimated = result["hands"][0]["scale_estimate"]
        self.assertIsNone(result["scale_calibration"])
        self.assertEqual(estimated["method"], "mediapipe_world_landmarks")
        self.assertAlmostEqual(estimated["pixels_per_mm"], 4, places=3)
        self.assertGreaterEqual(estimated["landmark_pairs"], 3)
        region = result["hands"][0]["regions"][0]
        self.assertEqual(region["physical_size_mm"]["method"], "mediapipe_world_landmarks")

        calibrated = ScaleEstimate.from_reference_line(80, 10)
        override = analyze_image(image, FixedDetector(hand), scale_calibration=calibrated)
        self.assertEqual(override["hands"][0]["scale_estimate"]["method"], "reference_line")
        self.assertEqual(override["hands"][0]["scale_estimate"]["pixels_per_mm"], 8)

        unusable_world = DetectedHand(POINTS, world_landmarks=tuple((0, 0, 0) for _ in POINTS))
        unavailable = analyze_image(image, FixedDetector(unusable_world))
        self.assertIsNone(unavailable["hands"][0]["scale_estimate"])

    def test_fingers_cut_off_by_an_object_are_located_from_the_skin_outline(self):
        image = Image.new("RGB", (400, 400), (238, 239, 241))
        draw = ImageDraw.Draw(image)
        tips = ((112, 60), (192, 40), (272, 70))

        for x, y in tips:
            draw.rounded_rectangle((x - 22, y, x + 22, 300), radius=22, fill=(179, 125, 98))

        draw.ellipse((50, 180, 350, 390), fill=(40, 60, 140))
        result = analyze_image(image, FixedDetector(), previews=True)
        candidates = sorted(result["partial_fingertips"], key=lambda region: region["tip_position"]["x"])

        self.assertEqual(len(candidates), 3)

        for region, (x, y) in zip(candidates, tips, strict=True):
            self.assertEqual(region["location_source"], "Skin outline")
            self.assertAlmostEqual(region["tip_position"]["x"], x, delta=6)
            self.assertAlmostEqual(region["tip_position"]["y"], y, delta=6)
            self.assertIn("partial_surface_unverified", region["reasons"])

    def test_touching_fingertips_are_split_at_the_notches_between_them(self):
        image = Image.new("RGB", (400, 400), (238, 239, 241))
        draw = ImageDraw.Draw(image)
        tips = ((96, 170), (148, 150), (200, 120), (252, 150), (304, 170))

        for x, y in tips:
            draw.rounded_rectangle((x - 28, y, x + 28, 260), radius=28, fill=(179, 125, 98))

        draw.rectangle((40, 190, 360, 330), fill=(40, 60, 140))
        candidates = analyze_image(image, FixedDetector())["partial_fingertips"]

        # Without ridge texture, a plain backdrop confirms only the fingertip with a free shoulder.
        self.assertEqual([region["location_source"] for region in candidates], ["Skin outline"])
        self.assertAlmostEqual(candidates[0]["tip_position"]["x"], tips[2][0], delta=6)
        self.assertAlmostEqual(candidates[0]["tip_position"]["y"], tips[2][1], delta=6)

    def test_outline_fingertip_on_a_busy_backdrop_needs_ridge_texture(self):
        rng = np.random.default_rng(7)
        backdrop = np.stack((rng.integers(20, 60, (640, 640)), rng.integers(80, 200, (640, 640)),
                             rng.integers(80, 200, (640, 640))), axis=-1).astype(np.uint8)
        shape = Image.new("L", (640, 640))
        ImageDraw.Draw(shape).rounded_rectangle((250, 120, 380, 560), radius=65, fill=255)
        finger = np.asarray(shape) > 0
        ridges = 12 * np.cos(2 * np.pi * np.arange(640) / 6)[:, None, None]

        for wave, expected in ((ridges, 1), (0, 0)):
            pixels = np.where(finger[..., None], np.array((179, 125, 98)) + wave, backdrop)
            image = Image.fromarray(pixels.astype(np.uint8))
            ImageDraw.Draw(image).rectangle((200, 440, 430, 600), fill=(40, 60, 140))
            candidates = analyze_image(image, FixedDetector())["partial_fingertips"]

            self.assertEqual(len(candidates), expected)

            for region in candidates:
                self.assertEqual(region["location_source"], "Skin outline")
                self.assertAlmostEqual(region["tip_position"]["x"], 315, delta=8)
                self.assertAlmostEqual(region["tip_position"]["y"], 120, delta=8)

    def test_outline_locator_ignores_shapes_without_a_finger_end(self):
        for shape in ("ellipse", "chord", "rectangle"):
            with self.subTest(shape=shape):
                image = Image.new("RGB", (400, 400), (238, 239, 241))
                draw = ImageDraw.Draw(image)

                if shape == "ellipse":
                    draw.ellipse((120, 120, 280, 280), fill=(179, 125, 98))
                elif shape == "chord":
                    draw.chord((100, 120, 300, 320), 180, 360, fill=(179, 125, 98))
                else:
                    draw.rectangle((170, 80, 230, 320), fill=(179, 125, 98))

                self.assertEqual(analyze_image(image, FixedDetector())["partial_fingertips"], [])

    def test_outline_locator_does_not_repeat_a_fingertip_traced_from_landmarks(self):
        size = 850
        joint, tip = np.asarray(POINTS)[[7, 8]] * size
        along = (tip - joint) / np.linalg.norm(tip - joint)
        image = Image.new("RGB", (size, size), (238, 239, 241))
        draw = ImageDraw.Draw(image)
        start, end = tip - 190 * along, tip - 25 * along
        draw.line((*start, *end), fill=(179, 125, 98), width=50)
        draw.ellipse((*(end - 25), *(end + 25)), fill=(179, 125, 98))
        world = tuple((x, y, 0) for x, y in POINTS)

        alone = analyze_image(image, FixedDetector())["partial_fingertips"]
        self.assertEqual([region["location_source"] for region in alone], ["Skin outline"])
        self.assertAlmostEqual(alone[0]["tip_position"]["x"], tip[0], delta=8)
        self.assertAlmostEqual(alone[0]["tip_position"]["y"], tip[1], delta=8)

        traced = analyze_image(image, FixedDetector(DetectedHand(POINTS, "Left", world_landmarks=world)))
        self.assertEqual(traced["hands"][0]["regions"][2]["location"], "outlined")
        self.assertEqual(traced["partial_fingertips"], [])

    def test_rejected_silhouette_does_not_hide_a_confirmed_skin_outline(self):
        image = Image.new("RGB", (200, 240), (238, 239, 241))
        ImageDraw.Draw(image).rounded_rectangle((75, 60, 125, 264), radius=25, fill=(179, 125, 98))
        point, axis = np.array((100., 60.)), np.array((0., -1.))
        shaft = FingerCap(point, axis, 50.)
        outline = FingerCap(point, axis, 50., "Skin outline")
        pose = Mock(spec=HandPoseRefiner)
        with (
            patch("bio_scanner.partial_fingers.split_tips", return_value=[]),
            patch("bio_scanner.partial_fingers.component_cap", return_value=shaft),
            patch("bio_scanner.partial_fingers.outline_caps", return_value=[outline]),
            patch("bio_scanner.partial_fingers.pad_texture_supported", return_value=False),
            patch("bio_scanner.partial_fingers.pose_confirms", return_value=True),
        ):
            for boundary_is_clear, expected in ((False, "Skin outline"), (True, "Finger silhouette")):
                with self.subTest(boundary_is_clear=boundary_is_clear):
                    with patch("bio_scanner.partial_fingers.clear_boundary", return_value=boundary_is_clear):
                        self.assertEqual([cap.source for cap in finger_caps(image, pose)], [expected])

    def test_pose_cannot_confirm_an_outline_whose_pad_lands_on_an_occluder(self):
        image = Image.new("RGB", (320, 280), (238, 239, 241))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((70, 65, 120, 249), radius=25, fill=(179, 125, 98))
        draw.ellipse((143, 104, 237, 176), fill=(170, 166, 148))
        finger = FingerCap(np.array((95., 65.)), np.array((0., -1.)), 50., "Skin outline")
        medal_edge = FingerCap(np.array((232., 140.)), np.array((1., 0.)), 85., "Skin outline")

        with (
            patch("bio_scanner.partial_fingers.outline_caps", return_value=[medal_edge, finger]),
            patch("bio_scanner.partial_fingers.pose_confirms", return_value=True) as confirms,
        ):
            found = finger_caps(image, Mock(spec=HandPoseRefiner))

        self.assertEqual(len(found), 1)
        np.testing.assert_array_equal(found[0].point, finger.point)
        confirms.assert_called_once()

    def test_outline_recovery_retains_the_exposed_half_pad_in_front_of_an_occluder(self):
        image = Image.new("RGB", (320, 280), (238, 239, 241))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((70, 65, 156, 249), radius=40, fill=(179, 125, 98))
        draw.rectangle((64, 106, 163, 240), fill=(170, 166, 148))
        finger = FingerCap(np.array((113., 65.)), np.array((0., -1.)), 88., "Skin outline")

        with (
            patch("bio_scanner.partial_fingers.outline_caps", return_value=[finger]),
            patch("bio_scanner.partial_fingers.pose_confirms", return_value=True),
        ):
            result = analyze_image(image, FixedDetector(), pose_refiner=Mock(spec=HandPoseRefiner))

        crop, = result["partial_fingertips"]
        self.assertIn("partial_pad_only", crop["reasons"])
        self.assertNotIn("normalization", crop)
        self.assertLessEqual(max(point["y"] for point in crop["polygon"]), 106)

    def test_hand_pose_model_decides_which_outline_fingertips_are_kept(self):
        rng = np.random.default_rng(11)
        cap_center = np.array((240., 130.))
        skin = (179, 125, 98)

        class Refiner:
            def __init__(self, fingertip, score):
                self.fingertip, self.score = fingertip, score

            def predict(self, image, starting_points):
                points = np.zeros((21, 2))
                points[8] = self.fingertip

                return HandPose(points, np.full(21, self.score))

        for backdrop in ("plain", "busy"):
            if backdrop == "plain":
                image = Image.new("RGB", (480, 400), (238, 239, 241))
            else:
                image = Image.fromarray(rng.integers(0, 256, (400, 480, 3), dtype=np.uint8) // 3)

            draw = ImageDraw.Draw(image)
            draw.rectangle((215, 130, 265, 300), fill=skin)
            draw.ellipse((215, 105, 265, 155), fill=skin)
            draw.ellipse((140, 270, 340, 390), fill=(40, 70, 160))

            for name, refiner, expected in (
                ("fingertip on the cap", Refiner(cap_center - (0, 25) + (4, 6), .6), 1),
                ("fingertip elsewhere", Refiner(cap_center + (90, 60), .6), 0),
                ("uncertain fingertip", Refiner(cap_center - (0, 25), .1), 0),
            ):
                with self.subTest(backdrop=backdrop, pose=name):
                    candidates = analyze_image(image, FixedDetector(), pose_refiner=refiner)["partial_fingertips"]

                    self.assertEqual(len(candidates), expected)

    def test_rotation_retry_inverts_both_transposes_and_crop_offset(self):
        crop = parse_crop("0.25,0.2,0.75,0.8")
        for retry_angle in (90, -90):
            with self.subTest(angle=retry_angle):
                rotated_hand = DetectedHand(tuple(
                    (y, 1 - x) if retry_angle == 90 else (1 - y, x) for x, y in POINTS
                ), "Right")
                attempts = []

                def retry(image):
                    self.assertEqual(image.size, (180, 200))
                    attempts.append(image.size)
                    return [rotated_hand] if retry_angle == 90 or len(attempts) == 2 else []

                result = analyze_image(textured_image(), FixedDetector(), crop, rotation_retry=retry)
                self.assertEqual(result["rotation_attempts"][-1], {"rotation_deg_ccw": retry_angle, "hands": 1})
                self.assertEqual(result["hands"][0]["landmarks"][0], {"x": 200.0, "y": 204.0})
                self.assertEqual(result["hands"][0]["landmarks"][12], {"x": 200.0, "y": 88.8})

    def test_rotated_known_region_produces_same_masked_canonical_pixels(self):
        y, x = np.indices((170, 210))
        image = Image.fromarray(((x + 2 * y) % 256).astype(np.uint8)).convert("RGB")
        center, up = np.array([106.0, 83.0]), np.array([0.0, -1.0])
        original = extract_region(image, (0, 0, 210, 170), "Palm", center, up, 80, 112, [], True, 160)
        rotated = extract_region(
            image.transpose(Image.Transpose.ROTATE_90), (0, 0, 170, 210), "Palm",
            np.array([center[1], 210 - center[0]]), np.array([-1.0, 0.0]), 80, 112, [], True, 160,
        )
        self.assertEqual(original["alignment"]["rotation_deg_ccw"], 0)
        self.assertEqual(rotated["alignment"]["rotation_deg_ccw"], -90)

        def pixels(region):
            png = base64.b64decode(region["normalization"]["preview"].split(",", 1)[1])
            with Image.open(BytesIO(png)) as raster:
                return np.asarray(raster, dtype=np.int16)

        first, second = pixels(original), pixels(rotated)
        self.assertEqual(first.shape, (160, 160, 2))
        np.testing.assert_array_equal(first[..., 1], second[..., 1])
        self.assertEqual(first[0, 0, 1], 0)
        self.assertEqual(first[80, 80, 1], 255)
        self.assertLessEqual(np.abs(first - second).max(), 1)

    def test_only_visible_textured_pad_reaches_fingerprint_normalization(self):
        size = 850
        points = np.asarray(POINTS)
        joint, tip = points[[7, 8]] * size
        direction = tip - joint
        length = np.linalg.norm(direction)
        along = direction / length
        across = np.array([-along[1], along[0]])
        y, x = np.indices((size, size))
        offsets = np.stack((x - joint[0], y - joint[1]), axis=-1)
        forward = offsets @ along
        lateral = offsets @ across
        skin = (forward >= -15) & (forward <= length) & (abs(lateral - 5) < 25)
        coherent = 160 + 12 * np.cos(2 * np.pi * forward / 6)
        image = Image.fromarray(np.where(skin, coherent, 32).astype(np.uint8)).convert("RGB")
        smooth = Image.fromarray(np.where(skin, 160, 32).astype(np.uint8)).convert("RGB")
        world = tuple((x, y, 0) for x, y in POINTS)
        palm = DetectedHand(POINTS, "Left", world_landmarks=world)
        dorsal = DetectedHand(POINTS, "Right", world_landmarks=world)

        ready = analyze_image(image, FixedDetector(palm), previews=True)["hands"][0]
        self.assertEqual(ready["fingerprint_inputs"], ["Index"])
        index = ready["regions"][2]
        self.assertEqual(index["normalization"]["width"], 96)
        center = np.mean([(point["x"], point["y"]) for point in index["polygon"]], axis=0)
        self.assertAlmostEqual(float(np.dot(center - joint, across)), 5, delta=4)
        self.assertAlmostEqual(index["ridge_evidence"]["period_px"], 6, delta=1.6)

        on_back = analyze_image(image, FixedDetector(dorsal), previews=True)["hands"][0]
        blurred = analyze_image(smooth, FixedDetector(palm), previews=True)["hands"][0]
        covering = DetectedHand(tuple((x + .005, y) for x, y in POINTS), "Left", world_landmarks=world)
        overlapped = analyze_image(image, FixedDetector(palm, covering), previews=True)["hands"][0]
        for blocked in (on_back, blurred, overlapped):
            self.assertEqual(blocked["fingerprint_inputs"], [])
            self.assertNotIn("normalization", blocked["regions"][2])
        self.assertIn("back_of_hand", on_back["regions"][2]["reasons"])
        self.assertIn(on_back["regions"][2]["texture"]["status"], ("candidate", "supported"))
        self.assertIn("no_ridge_evidence", blurred["regions"][2]["reasons"])
        self.assertIn("other_hand_overlap", overlapped["regions"][2]["reasons"])
        self.assertEqual(blurred["regions"][2]["location"], "outlined")
        self.assertIn("preview", blurred["regions"][2]["source_crop"])
        self.assertEqual(overlapped["regions"][2]["location"], "estimated")
        review = overlapped["regions"][2]["landmark_review_area"]
        self.assertIn("preview", review)
        self.assertGreaterEqual(min(review["width"], review["height"]), 8)
        self.assertLessEqual(review["x"] + review["width"], image.width)
        self.assertLessEqual(review["y"] + review["height"], image.height)

        class Refiner(HandPoseRefiner):
            def __init__(self):
                pass

            def predict(self, image: Image.Image, starting_points: np.ndarray, *, upright: bool = True) -> HandPose:
                _ = image, starting_points, upright
                return HandPose(points * size, np.full(21, .9))

        shifted = list(POINTS)
        shifted[7:9] = [(x + .064, y) for x, y in shifted[7:9]]
        displaced = DetectedHand(tuple(shifted), "Left", world_landmarks=world)
        recovered = analyze_image(image, FixedDetector(displaced), pose_refiner=Refiner())["hands"][0]
        self.assertEqual(recovered["regions"][2]["location_source"], "RTMPose")
        self.assertEqual(recovered["regions"][2]["location"], "outlined")
        self.assertLess(abs(recovered["regions"][2]["tip_position"]["x"] - tip[0]), 10)

    def test_single_edge_is_not_a_ridge_pattern(self):
        pixels = np.full((48, 55), 95, dtype=np.float32)
        pixels[:, 27:] = 180
        self.assertFalse(ridge_evidence(pixels)["detected"])

    def test_larger_fingertip_crop_preserves_inner_evidence_near_frame_edge(self):
        y, _ = np.indices((80, 80))
        frame = Image.fromarray((140 + 15 * np.cos(y * 2 * np.pi / 6)).astype(np.uint8)).convert("RGB")
        geometry = (frame, (0, 0, 80, 80), "Index", np.array([22., 40.]), np.array([0., -1.]), 42, 44)
        original = extract_region(*geometry, [], True, 96, fingerprint=True)
        larger = extract_region(*geometry, [], True, 96, fingerprint=True, crop_scale=1.2)
        self.assertEqual((larger["width_px"], larger["height_px"]), (50.4, 52.8))
        self.assertEqual(larger["quality_area"]["coverage"], 1)
        self.assertLess(larger["coverage"], 1)
        self.assertEqual(larger["ridge_evidence"], original["ridge_evidence"])
        self.assertEqual(larger["status"], "extracted")
        self.assertIn("preview", larger["sharpened"])

    def test_manual_pad_checks_selected_source_pixels_without_landmarks(self):
        y, _ = np.indices((100, 120))
        image = Image.fromarray((140 + 15 * np.cos(y * 2 * np.pi / 6)).astype(np.uint8)).convert("RGB")
        result = inspect_pad(image, parse_crop("0.25,0.1,0.75,0.8"))
        self.assertEqual(result["analysis_area"], {"x": 30, "y": 10, "width": 60, "height": 70})
        self.assertTrue(result["source"]["ridge_evidence"]["detected"])
        self.assertIn("preview", result["sharpened"])
        self.assertNotIn("normalization", result)
        small = inspect_pad(image, parse_crop("0.25,0.1,0.35,0.2"))
        self.assertIsNone(small["source"]["ridge_evidence"])

    def test_local_texture_keeps_source_coordinates_and_declines_blurred_patch(self):
        y, x = np.indices((120, 150))
        localized = (52 <= x) & (x < 108) & (30 <= y) & (y < 84)
        pixels = np.where(localized, 140 + 15 * np.cos(y * 2 * np.pi / 6), 140)
        image = Image.fromarray(pixels.astype(np.uint8))
        result = scan_texture(image, (100, 200))
        self.assertEqual(result["status"], "supported")
        best = result["windows"][0]
        self.assertTrue(best["cross_scale"])
        self.assertTrue(150 <= best["x"] <= 187 and 225 <= best["y"] <= 263)
        self.assertAlmostEqual(best["period_px"], 6, delta=1)
        self.assertEqual(scan_texture(image.filter(ImageFilter.GaussianBlur(4)))["status"], "unconfirmed")

    def test_whole_image_passes_and_keeps_pixel_coordinates(self):
        detector = FixedDetector(DetectedHand(POINTS, "Right", 0.92))
        result = analyze_image(textured_image(), detector)
        self.assertEqual(result["mode"], "whole_image")
        self.assertEqual(detector.size, (400, 300))
        self.assertEqual(result["hands"][0]["landmarks"][0], {"x": 200.0, "y": 240.0})
        self.assertEqual(result["hands"][0]["handedness"], "Right")
        self.assertTrue(result["hands"][0]["usable_for_roi"])
        self.assertIsNone(result["hands"][0]["scale_estimate"])

    def test_crop_maps_to_original_pixels_and_preserves_native_scale(self):
        detector = FixedDetector(DetectedHand(POINTS))
        result = analyze_image(textured_image(), detector, parse_crop("0.25,0.2,0.75,0.8"))
        self.assertEqual(result["mode"], "selected_area")
        self.assertEqual(detector.size, (200, 180))
        hand = result["hands"][0]
        self.assertEqual(hand["landmarks"][0], {"x": 200.0, "y": 204.0})
        self.assertAlmostEqual(hand["palm_span_px"], 52.28, places=2)
        self.assertGreaterEqual(hand["box"]["x"], 100)

    def test_flat_image_rejects_detected_hand_but_keeps_box(self):
        result = analyze_image(Image.new("RGB", (400, 300)), FixedDetector(DetectedHand(POINTS)))
        self.assertEqual(result["status"], "hands_detected")
        self.assertFalse(result["hands"][0]["usable_for_roi"])
        self.assertEqual(result["hands"][0]["reasons"], ["low_palm_detail"])
        self.assertGreater(result["hands"][0]["box"]["width"], 0)

    def test_small_edge_clipped_and_empty_results(self):
        points = tuple((x * 0.16, y * 0.22) for x, y in POINTS[:-1]) + ((0.0, 0.05),)
        result = analyze_image(textured_image(), FixedDetector(DetectedHand(points)))
        self.assertIn("small_palm_span", result["hands"][0]["reasons"])
        self.assertIn("possible_edge_clipping", result["hands"][0]["review_reasons"])
        self.assertEqual(analyze_image(textured_image(), FixedDetector())["status"], "no_hands_detected")

    def test_clipped_fingertip_keeps_visible_palm_and_marks_affected_region(self):
        points = list(POINTS)
        points[3:5] = ((0.06, 0.59), (-0.05, 0.54))
        result = analyze_image(textured_image(), FixedDetector(DetectedHand(tuple(points), "Left")), previews=True)
        hand = result["hands"][0]
        self.assertTrue(hand["usable_for_roi"])
        self.assertIn("possible_edge_clipping", hand["review_reasons"])
        palm, thumb, *_ = hand["regions"]
        self.assertEqual(palm["coverage"], 1)
        self.assertIn("outside_analysis_area", thumb["reasons"])
        self.assertTrue(palm["preview"].startswith("data:image/jpeg;base64,"))
        self.assertNotIn("normalization", palm)
        self.assertNotIn("normalization", thumb)

    def test_invalid_crop_and_exif_rotation(self):
        for crop in ("0,0,0,1", "0,0,1,1.1", "0,nan,1,1", "0,0,1"):
            with self.subTest(crop=crop), self.assertRaises(ValueError):
                parse_crop(crop)
        encoded = BytesIO()
        image = Image.new("RGB", (20, 12))
        exif = image.getexif()
        exif[274] = 6
        image.save(encoded, "JPEG", exif=exif)
        self.assertEqual(load_image(encoded.getvalue()).size, (12, 20))

    def test_hagrid_false_detection_and_missed_annotation(self):
        good = (0.2, 0.1, 0.6, 0.8)
        self.assertEqual(compare_boxes([good, (0, 0, 0.1, 0.1)], [good, good]), ({1}, {1}))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            textured_image().save(folder / "scene.jpg")
            (folder / "annotation.json").write_text(
                json.dumps({"scene": {"bboxes": [good], "labels": ["no_gesture"]}}), encoding="utf-8"
            )
            result = evaluate(FixedDetector(), folder, folder, limit=1, seed=41)
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["review"][0]["missed_annotation_indices"], [0])


if __name__ == "__main__":
    unittest.main()
