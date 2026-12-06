import unittest

import numpy as np
from scipy import ndimage

from redraw.align import cut, find_shift, import_one, skin_offset, translate

H, W = 200, 240
SKIN = np.array([230.0, 200.0, 190.0])


def picture(seed=0):
    """A smooth, textured RGB picture (anime-like flat areas with soft edges)."""
    r = np.random.default_rng(seed)
    return np.dstack([ndimage.gaussian_filter(r.random((H, W)), 3) * 600 % 255 for _ in range(3)])


def disk(cx=120, cy=100, rad=30):
    yy, xx = np.mgrid[:H, :W]
    return np.hypot(xx - cx, yy - cy) <= rad


class Shift(unittest.TestCase):
    def test_finds_how_far_the_redrawn_picture_moved(self):
        base, m = picture(), disk()
        red = np.roll(base, (-10, -4), (0, 1))                   # drawn 4 px left and 10 px up
        red[np.roll(m, (-10, -4), (0, 1))] = picture(1)[m]        # and something else inside the mask
        dx, dy, resid = find_shift(base, red, m)
        self.assertEqual((dx, dy), (-4, -10))
        self.assertLess(resid, 1.0)
        back = translate(red, dx, dy)
        ring = ~ndimage.binary_dilation(m, iterations=16)
        ring[:12] = ring[-12:] = False; ring[:, :12] = ring[:, -12:] = False
        self.assertLess(np.abs(back - base)[ring].max(), 1e-6)

    def test_nothing_moved(self):
        base, m = picture(), disk()
        red = base.copy(); red[m] = 0
        self.assertEqual(find_shift(base, red, m)[:2], (0, 0))


class Color(unittest.TestCase):
    def test_measures_the_skin_colour_drift_inside_the_mask(self):
        base = np.zeros((H, W, 3)) + SKIN
        face, m = np.ones((H, W), bool), disk()
        red = base.copy(); red[m] += (11, 12, 6)                  # the redrawn skin came out lighter
        red[disk(120, 100, 8)] = (90, 40, 40)                     # with a mouth in the middle
        off = skin_offset(base, red, m, face)
        self.assertTrue(np.allclose(off, (-11, -12, -6)))

    def test_no_skin_nearby_means_no_correction(self):
        base = picture(); m = disk()
        self.assertTrue(np.allclose(skin_offset(base, base, m, np.zeros((H, W), bool)), 0))


class Cut(unittest.TestCase):
    def test_only_inside_the_mask_with_a_soft_edge(self):
        m = disk()
        part = cut(picture(), m, feather=6)
        self.assertEqual(part.shape, (H, W, 4))
        self.assertTrue((part[~m, 3] == 0).all())                 # outside the mask: nothing
        inner = ndimage.distance_transform_edt(m) > 6
        self.assertTrue((part[inner, 3] == 255).all())
        edge = m & ~inner
        self.assertTrue(((part[edge, 3] > 0) & (part[edge, 3] < 255)).any())


class ImportOne(unittest.TestCase):
    def test_a_redrawn_mouth_is_lined_up_and_cut(self):
        base, m = picture(), disk()
        red = np.roll(base, (3, -2), (0, 1)); red[np.roll(m, (3, -2), (0, 1))] = 128
        r = import_one(base, red, m, np.ones((H, W), bool))
        self.assertIsNone(r["refused"])
        self.assertEqual((r["dx"], r["dy"]), (-2, 3))
        self.assertTrue((r["part"][~m, 3] == 0).all())
        self.assertTrue(np.allclose(r["part"][ndimage.distance_transform_edt(m) > 7, :3], 128))

    def test_a_whole_new_picture_is_refused(self):
        r = import_one(picture(0), 255 - picture(5), disk(), np.ones((H, W), bool))
        self.assertIsNotNone(r["refused"])

    def test_moved_differently_near_and_far_is_refused(self):
        # a regenerated picture: around the mouth it is 2 px off, the rest of the picture 10 px (like mouth_open.png)
        g = np.random.default_rng(3)
        big = np.dstack([ndimage.gaussian_filter(g.random((600, 600)), 3) * 600 % 255 for _ in range(3)])
        yy, xx = np.mgrid[:600, :600]
        r0 = np.hypot(xx - 300, yy - 300)
        red = np.roll(big, 10, 1)
        red[r0 <= 100] = np.roll(big, 2, 1)[r0 <= 100]
        r = import_one(big, red, r0 <= 20, np.ones((600, 600), bool))
        self.assertEqual((r["dx"], r["dy"]), (2, 0))
        self.assertIsNotNone(r["refused"])

    def test_a_smaller_result_is_scaled_back(self):
        base, m = picture(), disk()
        from PIL import Image
        small = np.asarray(Image.fromarray(base.astype(np.uint8)).resize((W // 2, H // 2), Image.LANCZOS), float)
        r = import_one(base.astype(np.uint8).astype(float), small, m, np.ones((H, W), bool))
        self.assertEqual(r["part"].shape, (H, W, 4))


if __name__ == "__main__":
    unittest.main()
