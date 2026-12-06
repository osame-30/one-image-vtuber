import tempfile, unittest
from pathlib import Path

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer

from redraw.layers import base_name, fit, load


class Names(unittest.TestCase):
    def test_side_and_number_are_dropped(self):
        self.assertEqual(base_name("eyewhite-l"), "eyewhite")
        self.assertEqual(base_name("Ears-R"), "ears")
        self.assertEqual(base_name("neckwear 2"), "neckwear")
        self.assertEqual(base_name("front hair"), "front hair")
        self.assertEqual(base_name("mouth close"), "mouth")      # kirishima-mio's closed mouth is the mouth line
        self.assertIsNone(base_name("mouth open"))


class Fit(unittest.TestCase):
    def test_see_through_square_onto_a_tall_picture(self):
        # See-through pads a 1024 x 1536 picture to a square and shrinks it to 1280
        s, ox, oy = fit((1280, 1280), (1024, 1536))
        self.assertAlmostEqual(s, 1.2)
        self.assertAlmostEqual(ox, 256.0)
        self.assertAlmostEqual(oy, 0.0)

    def test_same_size(self):
        self.assertEqual(fit((2048, 3072), (2048, 3072)), (1.0, 0.0, 0.0))


class Load(unittest.TestCase):
    def test_left_and_right_merge_and_land_on_the_picture(self):
        psd = PSDImage.new("RGBA", (100, 100))
        for name, x in (("eyewhite-l", 20), ("eyewhite-r", 60)):
            a = np.zeros((10, 10, 4), np.uint8); a[...] = (255, 255, 255, 255)
            psd.append(PixelLayer.frompil(Image.fromarray(a), psd, name, 40, x))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "t.psd"; psd.save(f)
            L = load(f, (50, 100))          # a 50 x 100 picture, padded to 100 x 100 by See-through
        e = L["eyewhite"] > 127
        self.assertEqual(e.shape, (100, 50))
        ys, xs = np.nonzero(e)
        # psd x 20..29 and 60..69 -> picture x = psd x - 25
        self.assertEqual((xs.min(), xs.max()), (0, 44))
        self.assertEqual((ys.min(), ys.max()), (40, 49))


if __name__ == "__main__":
    unittest.main()
