import unittest

import numpy as np
from PIL import Image

from bio_scanner.dataset_showcase import evidence, source_kind


class DatasetShowcaseTests(unittest.TestCase):
    def test_periodic_neutral_background_is_rejected_as_a_fingertip(self):
        stripes = np.tile(np.where(np.arange(120) % 8 < 4, 145, 180), (120, 1)).astype(np.uint8)
        background = Image.fromarray(np.repeat(stripes[:, :, None], 3, axis=2))
        self.assertIsNone(evidence(background, (0, 0, 1, 1), "photo"))

    def test_spoofs_palm_crops_and_degraded_copies_are_controls(self):
        self.assertEqual(source_kind("colfispoof", {"group": "PAI: dragonskin"}), "control")
        self.assertEqual(source_kind("iitd-palmprint", {"group": "Normalized palm crops"}), "control")
        self.assertEqual(source_kind("variants", {"group": "scale"}), "control")
        self.assertEqual(source_kind("fingerprint-reference-full", {"group": "Optical scan (paired DS1)"}), "optical")
