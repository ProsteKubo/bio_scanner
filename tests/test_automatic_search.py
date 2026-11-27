"""Automatic search contracts; real-photo coverage lives in browser_ui.cjs."""
import unittest
from unittest.mock import patch

from PIL import Image
from bio_scanner.core.detection import DetectedHand
from bio_scanner.core.pipeline import analyze_image, restore_rotated_hand
from bio_scanner.quality.automatic import best_processing
from test_detection_stage import FixedDetector, POINTS


class AutomaticSearchTests(unittest.TestCase):
    def test_all_orientations_add_missing_hands_without_duplicates_after_a_first_hit(self):
        first = DetectedHand(tuple((x - .2, y) for x, y in POINTS), "Right")
        second = DetectedHand(tuple((x + .25, y) for x, y in POINTS), "Left")
        calls = []

        def rotated(image):
            angle = (90, -90, 180)[len(calls)]
            calls.append(image.size)
            def turn(hand):
                points = tuple((y, 1 - x) if angle == 90 else (1 - y, x) if angle == -90
                               else (1 - x, 1 - y) for x, y in hand.landmarks)
                return DetectedHand(points, hand.handedness)
            return [turn(first), turn(second)]

        with patch("bio_scanner.core.pipeline.partial_fingertips", return_value=[]):
            result = analyze_image(Image.new("RGB", (800, 600)), FixedDetector(first),
                                   rotation_retry=rotated, all_rotations=True)
        self.assertEqual(calls, [(600, 800), (600, 800), (800, 600)])
        self.assertEqual(len(result["hands"]), 2)
        self.assertEqual([a["new_hands"] for a in result["rotation_attempts"]], [1, 0, 0])
        self.assertEqual(result["hands"][1]["landmarks"][0], {"x": 600., "y": 480.})

    def test_rotation_restores_image_and_world_axes(self):
        world = tuple((x, y, .1) for x, y in POINTS)
        original = DetectedHand(POINTS, world_landmarks=world)
        for angle in (90, -90, 180):
            points = tuple((y, 1-x) if angle == 90 else (1-y, x) if angle == -90 else (1-x, 1-y)
                           for x, y in POINTS)
            turned_world = tuple((y, -x, z) if angle == 90 else (-y, x, z) if angle == -90 else (-x, -y, z)
                                 for x, y, z in world)
            restored = restore_rotated_hand(DetectedHand(points, world_landmarks=turned_world), angle)
            for expected, actual in zip(original.landmarks, restored.landmarks):
                for a, b in zip(expected, actual): self.assertAlmostEqual(a, b)
            self.assertEqual(restored.world_landmarks, world)

    def test_best_processing_excludes_invented_patterns_and_upscaled_results(self):
        def method(id, score, preservation, scale="same-scale"):
            return dict(id=id, label=id, status="ready", preview="local preview", scale_kind=scale,
                        nfiq2=dict(status="scored", score=score), comparison=dict(preservation=preservation),
                        selection_eligible=preservation=="source-consistent" and scale=="same-scale")
        result = dict(nfiq2=dict(status="scored", score=20),
                      texture=dict(spectral_quality=dict(status="supported", supported_area_fraction=.2)),
                      enhancement_study=dict(methods=[method("invented", 99, "not-preserved"),
                                                       method("upscaled", 90, "source-consistent", "upscaled"),
                                                       method("preserved", 42, "source-consistent")]))
        best = best_processing(result)
        self.assertEqual((best["method_id"], best["score"]), ("preserved", 42))
        self.assertTrue(best["source_supported"])

    def test_zero_score_and_no_score_remain_distinct(self):
        self.assertEqual(best_processing({"nfiq2": {"status": "scored", "score": 0},
                                         "texture": {"spectral_quality": {"status": "supported", "supported_area_fraction": .2}}})["score"], 0)
        best = best_processing({"nfiq2": {"status": "rejected"}})
        self.assertIsNone(best["score"])
        self.assertEqual(best["method_id"], "raw")
        self.assertFalse(best["source_supported"])

    def test_sparse_original_detail_cannot_become_an_eligible_quality_score(self):
        result = {"nfiq2": {"status": "scored", "score": 90},
                  "texture": {"spectral_quality": {"status": "supported", "supported_area_fraction": .0074}},
                  "enhancement_study": {"methods": [{"id": "filter", "label": "Filter", "status": "ready",
                      "preview": "local preview", "scale_kind": "same-scale", "selection_eligible": True,
                      "nfiq2": {"status": "scored", "score": 99}}]}}
        best = best_processing(result)
        self.assertEqual(best["method_id"], "raw")
        self.assertIsNone(best["score"])
        self.assertEqual(best["diagnostic_score"], 90)
        self.assertFalse(best["source_supported"])
