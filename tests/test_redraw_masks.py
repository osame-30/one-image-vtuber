import unittest

import numpy as np
from scipy import ndimage

from redraw.masks import eyes, forehead, mouth

H, W = 240, 200


def ell(cx, cy, rx, ry):
    yy, xx = np.mgrid[:H, :W]
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1


def face_layers():
    """A front-facing face 140 px wide: eyes at y 110, brows at y 88, nose at y 135, mouth line at y 160, chin at y 210,
    bangs down to y 100 (one strand to y 112 between the eyes), ears outside the face."""
    L = {"face": ell(100, 120, 70, 90)}
    L["eyewhite"] = ell(70, 110, 14, 7) | ell(130, 110, 14, 7)
    L["irides"] = ell(70, 110, 6, 7) | ell(130, 110, 6, 7)
    L["eyelash"] = (ell(70, 104, 16, 4) | ell(130, 104, 16, 4))
    L["eyebrow"] = np.zeros((H, W), bool); L["eyebrow"][86:90, 55:85] = True; L["eyebrow"][86:90, 115:145] = True
    L["nose"] = ell(100, 135, 3, 4)
    L["mouth"] = np.zeros((H, W), bool); L["mouth"][159:162, 88:113] = True
    L["front hair"] = (np.mgrid[:H, :W][0] < 100) & ell(100, 100, 85, 80)
    L["front hair"][100:113, 96:104] = True
    L["ears"] = ell(28, 115, 6, 14) | ell(172, 115, 6, 14)
    return L


class Eyes(unittest.TestCase):
    def setUp(self):
        self.L = face_layers()
        self.m, self.keep, self.note = eyes(self.L)

    def test_covers_both_eyes_and_spares_the_brows(self):
        e = self.L["eyewhite"] | self.L["irides"] | self.L["eyelash"]
        self.assertTrue(self.m[e].all())
        self.assertFalse((self.m & self.L["eyebrow"]).any())

    def test_stays_near_the_eyes(self):
        ys, xs = np.nonzero(self.m)
        self.assertTrue(ys.min() >= 90 and ys.max() <= 130 and xs.min() >= 40 and xs.max() <= 160)

    def test_no_eyes_no_mask(self):
        L = {"face": self.L["face"]}
        m, keep, note = eyes(L)
        self.assertIsNone(m)
        self.assertIn("目", note)


class Mouth(unittest.TestCase):
    def setUp(self):
        self.L = face_layers()
        self.m, self.keep, self.note = mouth(self.L)

    def test_covers_the_mouth_with_room_below(self):
        self.assertTrue(self.m[self.L["mouth"]].all())
        ys, xs = np.nonzero(self.m)
        self.assertGreater(ys.max(), 175)          # room for an open mouth
        self.assertLess(ys.max(), 210)             # but not the chin
        self.assertGreater(xs.max() - xs.min(), 30)

    def test_spares_the_nose_and_the_jaw_line(self):
        self.assertFalse((self.m & self.L["nose"]).any())
        inside = ndimage.distance_transform_edt(self.L["face"])
        self.assertTrue((inside[self.m] >= 3).all())


class Forehead(unittest.TestCase):
    def setUp(self):
        self.L = face_layers()
        self.m, self.keep, self.note = forehead(self.L)

    def test_covers_the_bangs_on_the_face_down_to_the_eyes(self):
        over = self.L["front hair"] & self.L["face"]
        y = np.mgrid[:H, :W][0]
        self.assertTrue(self.m[over & (y >= 55) & (y < 112) & ~self.keep].all())   # keep wins over mask
        ys, _ = np.nonzero(self.m)
        self.assertLessEqual(ys.max(), 125)        # stops just under the eyes
        self.assertGreaterEqual(ys.min(), 45)      # and a quarter of the face width above the brows, not the crown

    def test_spares_the_ears(self):
        self.assertFalse((self.m & self.L["ears"]).any())

    def test_no_bangs_on_the_face(self):
        L = dict(self.L); L["front hair"] = np.zeros((H, W), bool)
        m, keep, note = forehead(L)
        self.assertIsNone(m)
        self.assertIn("前髪", note)


if __name__ == "__main__":
    unittest.main()
