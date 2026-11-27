import csv
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from bio_scanner.core.pipeline import Box, source_quality
from bio_scanner.core.regions import extract_region
from bio_scanner.quality.usefulness import candidate, record_assessment, selection, summarize
from bio_scanner.app.rank import write_outputs


def region(support=.2, score=30, reasons=(), outlined=True):
    return {
        "name": "Index", "kind": "fingertip", "location": "outlined" if outlined else "estimated",
        "status": "review", "reasons": list(reasons), "width_px": 70, "height_px": 90,
        "polygon": [{"x": 10, "y": 10}, {"x": 80, "y": 10}, {"x": 80, "y": 100}, {"x": 10, "y": 100}],
        "texture": {"spectral_quality": {"status": "supported", "tested_windows": 40,
                     "corroborated_windows": 8, "supported_area_fraction": support}},
        "nfiq2": {"status": "scored", "score": score, "scale_method": "ridge_spacing"}
        if score is not None else {"status": "rejected"},
    }


class UsefulnessTests(unittest.TestCase):
    def assess(self, **kwargs):
        return summarize([candidate(region(**kwargs), "Index")])

    def test_numeric_quality_cannot_replace_source_detail(self):
        result = self.assess(support=.007, score=90)
        self.assertEqual(result["group"], "weak_candidate")
        self.assertEqual(result["candidate"]["score"], 90)
        self.assertIn("original", result["reason"])

    def test_failed_scoring_keeps_source_detail_for_review_and_zero_is_a_score(self):
        self.assertEqual(self.assess(score=None)["group"], "possible_detail")
        zero = self.assess(score=0)
        self.assertEqual(zero["group"], "review_first")
        self.assertEqual(zero["candidate"]["score"], 0)

    def test_geometry_blocks_an_unsupported_upgrade(self):
        for reason in ("outside_analysis_area", "small_fingertip", "tips_overlap", "pad_points_away"):
            with self.subTest(reason=reason):
                self.assertEqual(self.assess(reasons=[reason])["group"], "possible_detail")
        self.assertEqual(self.assess(outlined=False)["group"], "possible_detail")
        self.assertEqual(self.assess(reasons=["back_of_hand"])["group"], "nothing_found")

    def test_unverified_enhancement_scores_do_not_drive_the_recommendation(self):
        original = region()
        before = deepcopy(original)
        value = candidate(original, "Index", scores=[
            {"score": 25, "method": "Unenhanced", "counts": True},
            {"score": 95, "method": "Invented periodic structure", "counts": False},
        ])
        result = summarize([value])
        self.assertEqual(result["candidate"]["score"], 25)
        self.assertEqual(original, before)
        self.assertEqual(result["candidate"]["source_polygon"][0], [10., 10.])

    def test_manual_material_control_and_manual_pad_are_not_certified_fingers(self):
        for support, expected in ((.03, "weak_candidate"), (.66, "possible_detail")):
            raw = region(support=support, score=80)
            inspected = {"analysis_area": {"width": 70, "height": 90},
                         "texture": raw["texture"], "nfiq2": raw["nfiq2"]}
            result = selection(inspected)
            self.assertEqual(result["group"], expected)
            self.assertIn("outline", " ".join(result["candidate"]["limitations"]))

    def test_missing_analysis_and_missing_detection_remain_distinct(self):
        self.assertEqual(summarize([], complete=False)["group"], "not_assessed")
        self.assertEqual(summarize([])["group"], "nothing_found")
        self.assertEqual(summarize([], failed=True)["group"], "analysis_failed")
        self.assertEqual(record_assessment({"status": "unreadable"})["group"], "analysis_failed")

    def test_reference_band_and_source_measurements_match_with_previews_on_or_off(self):
        y, _ = np.indices((120, 120))
        image = Image.fromarray(np.rint(135 + 24 * np.cos(2 * np.pi * y / 6)).astype(np.uint8)).convert("RGB")
        for scale, expected in ((12., "supported"), (40., "unconfirmed")):
            results = []
            for previews in (False, True):
                crop = extract_region(image, (0, 0, 120, 120), "Index", np.array([60., 60.]),
                                      np.array([0., -1.]), 80., 80., [], previews, 96,
                                      fingerprint=True, crop_scale=1.2, pixels_per_mm=scale,
                                      scale_method="reference_line")
                source_quality(image, Box(0, 0, 120, 120), crop, scale * 25.4, "reference_line")
                results.append(crop["source_quality"])
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0]["status"], expected)

    def test_complete_review_order_includes_promising_unscored_photos_ahead_of_weak_scores(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for name, raw in (("good.jpg", region(score=25)), ("unscored-detail.jpg", region(score=None)),
                              ("weak-high-score.jpg", region(score=90, support=.007))):
                path = root / name
                path.write_bytes(b"original is never copied")
                best = {"score": raw["nfiq2"].get("score"), "ridges_detected": name == "good.jpg",
                        "minutiae": 5, "region": "Index", "stage": "Detected crop", "method": "Unenhanced"}
                records.append({"path": str(path), "status": "analyzed", "best": best if best["score"] is not None else None,
                                "hands": 1, "fingertip_regions": 1,
                                "scored_regions": int(best["score"] is not None), "review_candidates": [candidate(raw, "Index")]})
            output = root / "output"
            write_outputs(output, records, root)
            with (output / "review.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([Path(row["path"]).name for row in rows],
                             ["good.jpg", "unscored-detail.jpg", "weak-high-score.jpg"])
            self.assertEqual([row["review_group"] for row in rows],
                             ["review_first", "possible_detail", "weak_candidate"])
            self.assertTrue(all(link.is_symlink() and link.exists() for link in (output / "review").iterdir()))


if __name__ == "__main__":
    unittest.main()
