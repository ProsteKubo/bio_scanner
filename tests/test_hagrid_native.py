from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from bio_scanner.download_hagrid_native import original_jpeg, publish_manifest, select_rows
from bio_scanner.hagrid_showcase import screen


class HagridNativeTests(unittest.TestCase):
    def test_extracts_original_bytes_and_verifies_zip_crc(self):
        original = b"original JPEG bytes" * 20
        for method in (ZIP_STORED, ZIP_DEFLATED):
            with self.subTest(method=method):
                buffer = BytesIO()
                with ZipFile(buffer, "w", compression=method) as archive:
                    archive.writestr("one/sample.jpg", original)
                with ZipFile(buffer) as archive:
                    member = archive.getinfo("one/sample.jpg")
                    local_record = buffer.getvalue()[member.header_offset:archive.start_dir]
                    self.assertEqual(original_jpeg(local_record, member), original)
                    member.CRC ^= 1
                    with self.assertRaisesRegex(OSError, "CRC"):
                        original_jpeg(local_record, member)

    def test_representative_and_large_hand_captures_use_distinct_subjects(self):
        labels = {
            image_id: {"user_id": subject, "bboxes": [[.1, .1, width, .5]], "labels": ["one"]}
            for image_id, subject, width in (("a", "same", .2), ("b", "same", .4),
                                            ("c", "other", .3), ("d", "third", .5))
        }
        rows = select_rows(labels, labels, "one", "holdout", 1, 3, random.Random(41))
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row["subject"] for row in rows}), 3)
        self.assertEqual([row["selection"] for row in rows], ["representative", "large hand", "large hand"])
        self.assertGreaterEqual(rows[1]["hand_box_short_side_fraction"], rows[2]["hand_box_short_side_fraction"])

    def test_publishes_only_native_images_that_meet_the_size_floor(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "source").mkdir()
            (folder / "source" / "annotations.zip").touch()
            for name in ("small.jpg", "large.jpg"):
                (folder / name).touch()
            rows = [
                {"file": "small.jpg", "source_dimensions": [720, 1280], "bytes": 0, "group": "one"},
                {"file": "large.jpg", "source_dimensions": [1080, 1920], "bytes": 0, "group": "one"},
            ]
            publish_manifest(folder, {"samples": rows})
            manifest = json.loads((folder / "manifest.json").read_text())
            self.assertEqual([row["file"] for row in manifest["samples"]], ["large.jpg"])
            self.assertFalse((folder / "small.jpg").exists())

    @patch("bio_scanner.hagrid_showcase.cv2.imread", return_value=np.zeros((80, 80), dtype=np.uint8))
    @patch("bio_scanner.hagrid_showcase.measure")
    def test_showcase_screen_stores_json_compatible_ridge_evidence(self, measure, _read_image):
        measure.return_value = {"passed": np.bool_(True), "faint": False, "stable_center": np.bool_(True),
                                "contrast": np.float64(4), "concentration": .7, "fit": .8, "frequency": .25}
        sample = {"id": "sample", "group": "one", "split": "holdout", "file": "sample.jpg",
                  "boxes": [[.1, .1, .8, .8]], "primary_box": 0}
        result = json.loads(json.dumps(screen((Path("data"), sample, None))))
        self.assertEqual(result["window"]["period_px"], 4)
        self.assertTrue(result["window"]["passed"])
