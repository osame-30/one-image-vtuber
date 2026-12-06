import unittest
import numpy as np
from scipy import ndimage
from finish.line import split_line, opacity_at, LUMA

SKIN, INK = (230, 200, 190), (60, 40, 40)


def face_img():
    """An oval face: skin, a ~3 px dark contour, and a soft 1 px rim outside it (alpha 128)."""
    yy, xx = np.mgrid[:120, :120]
    r = np.hypot((xx - 60) / 45, (yy - 60) / 55)
    f = np.zeros((120, 120, 4), np.float32)
    f[r <= 1] = (*SKIN, 255)
    f[(r <= 1) & (r > 0.93)] = (*INK, 255)
    f[(r > 1) & (r <= 1.02)] = (*INK, 128)
    return f


class SplitLine(unittest.TestCase):
    def setUp(self):
        self.face = face_img()
        self.new, self.line = split_line(self.face, (50, 70), "L")
        self.take = self.line[..., 3] == 255
        self.changed = (self.new != self.face).any(-1)

    def test_line_over_new_face_gives_the_face_back_exactly(self):
        out = np.where(self.take[..., None], self.line, self.new)
        self.assertTrue(np.array_equal(out, self.face))

    def test_line_is_only_beside_the_ear_on_that_side(self):
        ys, xs = np.nonzero(self.take)
        self.assertGreater(len(ys), 20)
        self.assertTrue((ys >= 48).all() and (ys < 72).all() and (xs < 60).all())   # the ear's rows, plus the 2 px ring
        self.assertTrue(set(np.unique(self.line[..., 3])) <= {0.0, 255.0})

    def test_face_alone_shows_skin_there(self):
        self.assertGreater(self.changed.sum(), 20)
        self.assertTrue((self.new[self.changed, :3] @ LUMA > 150).all())

    def test_line_layer_edge_sits_over_untouched_pixels(self):
        # the renderer softens the line layer's edge; under that edge the face must still be the original
        ring = ndimage.binary_dilation(self.changed, iterations=2) & (self.face[..., 3] >= 255)
        self.assertTrue(self.take[ring].all())

    def test_other_side_and_soft_rim_untouched(self):
        self.assertTrue(np.array_equal(self.new[:, 61:], self.face[:, 61:]))
        rim = self.face[..., 3] == 128
        self.assertTrue(np.array_equal(self.new[rim], self.face[rim]))

    def test_right_side(self):
        new, line = split_line(self.face, (50, 70), "R")
        xs = np.nonzero(line[..., 3])[1]
        self.assertTrue(len(xs) > 20 and (xs > 60).all())


class OpacityAt(unittest.TestCase):
    def test_fades_on_the_near_side_only(self):
        self.assertEqual([opacity_at(x, 1) for x in (-45, -15, 0, 15, 30, 45)], [1.0, 1.0, 1.0, 0.5, 0.0, 0.0])
        self.assertEqual([opacity_at(x, -1) for x in (-30, -15, 15)], [0.0, 0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
