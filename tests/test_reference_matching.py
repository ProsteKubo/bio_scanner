"""Reference boundaries: independent probes, failed extraction and uncertain photo scale."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from bio_scanner.evaluation.reference_matching import summary, trial
from bio_scanner.matching.reference import ReferenceGallery, pixel_digest


class ReferenceBoundaries(unittest.TestCase):
    def test_reencoded_image_has_same_pixel_identity(self):
        image = Image.new("RGB", (30, 40), (180, 90, 20))
        with TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.bmp", Path(folder) / "b.png"
            image.save(a); image.save(b)
            self.assertNotEqual(a.read_bytes(), b.read_bytes())
            with Image.open(a) as first, Image.open(b) as second:
                self.assertEqual(pixel_digest(first), pixel_digest(second))

    def test_no_minutiae_counts_as_a_failed_known_probe(self):
        row = {"id": "probe", "subject": 1, "sha256": "probe", "capture": 2}
        with patch("bio_scanner.matching.engine.Engine") as engine:
            reading = trial(engine, {"minutiae": 0}, row, [1], {})
            engine.scores.assert_not_called()
        stats = summary([reading], 40)
        self.assertEqual(stats["known_probes"], 1)
        self.assertEqual(stats["false_nonmatches"], 1)
        self.assertEqual(stats["identification_rate"], 0)

    def test_self_reference_cannot_win(self):
        with patch("bio_scanner.matching.engine.Engine") as engine:
            engine.scores.return_value = {"1": 500, "2": 3}
            result = trial(engine, {"minutiae": 20, "template": "fixture"},
                           {"id": "probe", "subject": 1, "sha256": "same", "capture": 2}, [1],
                           {"1": {"sha256": "same"}, "2": {"sha256": "other"}})
        self.assertNotIn("1", result["scores"])
        self.assertEqual(result["winner"], "2")

    def test_unscaled_photo_cannot_receive_positive_verdict(self):
        from io import BytesIO
        image = BytesIO(); Image.new("L", (64, 64), 100).save(image, "PNG")
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"BIO_SCANNER_REFERENCE_GALLERY": str(Path(folder) / "none")}):
            gallery = ReferenceGallery()
            result = gallery.compare(image.getvalue())
        self.assertEqual(result["status"], "needs_scale")
        self.assertEqual(result["verdict"], "inconclusive")

    def test_unsupported_photo_domain_stays_inconclusive_even_above_threshold(self):
        from io import BytesIO
        image = BytesIO(); Image.new("L", (64, 64), 100).save(image, "PNG")
        gallery = ReferenceGallery()
        gallery._pixels = {"2": "different pixels"}
        entry = {"id": "2", "sample": "reference", "subject": 2, "finger": 2, "sha256": "different"}
        with patch.object(gallery, "_load", return_value={"threshold": 40, "entries": [entry], "scope": "Optical pilot"}), \
             patch.object(gallery.engine, "extract", return_value={"minutiae": 30, "template": "fixture"}), \
             patch.object(gallery.engine, "scores", return_value={"2": 200}):
            result = gallery.compare(image.getvalue(), nominal_ppi=500)
        self.assertTrue(result["above_optical_threshold"])
        self.assertFalse(result["threshold_applicable"])
        self.assertEqual(result["verdict"], "inconclusive")


if __name__ == "__main__": unittest.main()
