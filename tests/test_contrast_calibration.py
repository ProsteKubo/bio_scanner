import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from bio_scanner.contrast_calibration import evaluate, run, summary
from bio_scanner.nfiq2 import best_score


class ContrastCalibrationTests(unittest.TestCase):
    def test_overlapping_subject_cannot_enter_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = {"subject": 1, "group": "Contactless raw frame"}
            rows = [dict(base, split=split) for split in ("development", "holdout")]
            (root / "manifest.json").write_text(json.dumps({"samples": rows}))
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                run(root, "development", [40])

    def test_no_source_support_skips_all_score_variants(self):
        image = Image.fromarray(np.full((120, 100), 127, np.uint8))
        self.assertEqual(evaluate(image, [40]), {"supported_fraction": 0., "methods": {}})

    def test_coverage_tracks_missing_scores_and_legitimate_zero(self):
        def reading(score, matched):
            return {"score": score, "matched": matched, "windows": 2}
        rows = [{"methods": {}}, {"methods": {"raw": reading(0, 2), "40": reading(30, 1)}},
                {"methods": {"raw": reading(25, 2), "40": reading(0, 2)}}]
        result = summary(rows, "40")
        self.assertEqual(result["crops"], 3)
        self.assertEqual(result["scored"], 2)
        self.assertEqual(result["mean_usable_score"], 5)
        self.assertEqual(result["median_paired_delta"], 2.5)
        self.assertEqual(best_score([{"status": "rejected", "local_contrast": {"status": "scored", "score": 0}}]), 0)
