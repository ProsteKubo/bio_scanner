import unittest

import numpy as np

from PIL import Image

from bio_scanner.partial_fingers import FingerCap, foreground, single_finger


class SingleFingerTests(unittest.TestCase):
    def test_cap_must_be_one_finger_as_wide_as_itself(self):
        # A finger 60 px wide pointing up with its tip at y = 40.
        finger = np.zeros((400, 400), np.uint8)
        finger[40:, 170:230] = 1
        cap = FingerCap(np.array([200., 40.]), np.array([0., -1.]), 60.)
        self.assertTrue(single_finger(finger, cap))

        # Three separated fingers fitted as one 220 px wide "finger" (an arm and hand clipped by the frame).
        hand = np.zeros((400, 400), np.uint8)
        for left in (90, 170, 250):
            hand[40:, left:left + 60] = 1
        wide = FingerCap(np.array([200., 40.]), np.array([0., -1.]), 220.)
        self.assertFalse(single_finger(hand, wide))
        self.assertFalse(single_finger(np.zeros_like(hand), cap))


class MonochromeForegroundTests(unittest.TestCase):
    def test_light_fingertip_pads_stay_in_the_mask_of_a_gray_photo(self):
        # Backdrop 233 with slight noise; a large dark palm (separation 120) and light pads (separation 50).
        # Otsu alone puts its cutoff at 50 here, between the pads and the palm, and drops the pads.
        rng = np.random.default_rng(3)
        gray = 233 + rng.integers(-2, 3, (300, 300))
        gray[120:, 40:260] = 113
        for left in (70, 130, 190):
            gray[60:120, left:left + 40] = 183
        image = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8)).convert("RGB")
        mask, background = foreground(image)
        self.assertIsNotNone(background)
        self.assertTrue(mask[90, 90] and mask[90, 150] and mask[90, 210], "fingertip pads were cut out")
        self.assertTrue(mask[200, 150])
        self.assertFalse(mask[30, 30] or mask[90, 120])


if __name__ == "__main__":
    unittest.main()
