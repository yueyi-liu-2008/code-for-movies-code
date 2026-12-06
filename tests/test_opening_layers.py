import unittest

import numpy as np
from PIL import Image, ImageDraw

from movie.opening_layers import _fill_background, _rigid_layer


class OpeningLayersTests(unittest.TestCase):
    def test_rigid_subject_uses_one_scale_and_preserves_the_original_cutout(self):
        donor = Image.new("L", (120, 80))
        draw = ImageDraw.Draw(donor)
        draw.ellipse((30, 35, 49, 54), fill=255)
        guide = Image.new("L", donor.size)
        ImageDraw.Draw(guide).rectangle((60, 25, 89, 55), fill=255)
        rgb, alpha = _rigid_layer(np.full((80, 120, 3), 170, dtype=np.uint8), guide, donor)
        y, x = np.nonzero(alpha[:, :, 0] > 0.5)
        self.assertAlmostEqual(x.mean(), 74.5, delta=1)
        self.assertAlmostEqual(y.mean(), 40, delta=1)
        self.assertAlmostEqual(np.ptp(x), np.ptp(y), delta=1)
        self.assertFalse(alpha[25, 60, 0] > 0.5)
        self.assertEqual(rgb.shape, (80, 120, 3))
        ImageDraw.Draw(guide).rectangle((5, 10, 90, 55), fill=255)
        with self.assertRaisesRegex(ValueError, "scale"):
            _rigid_layer(np.zeros_like(rgb, dtype=np.uint8), guide, donor)

    def test_background_hole_respects_material_boundary(self):
        frame = np.zeros((40, 60, 3), dtype=np.float32)
        frame[:, :30] = (18, 30, 120)
        frame[:, 30:] = (110, 80, 40)
        guide = Image.new("RGB", (60, 40), "#fafafa")
        ImageDraw.Draw(guide).rectangle((30, 0, 59, 39), fill="#222222")
        missing = np.zeros((40, 60), dtype=bool)
        missing[15:26, 23:36] = True
        frame[missing] = (255, 0, 255)
        fixed = _fill_background(frame, missing, np.zeros_like(missing), guide)
        np.testing.assert_array_equal(fixed[20, 28], (18, 30, 120))
        np.testing.assert_array_equal(fixed[20, 31], (110, 80, 40))
