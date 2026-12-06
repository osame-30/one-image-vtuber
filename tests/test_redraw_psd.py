import tempfile
import unittest
from pathlib import Path

import numpy as np

from redraw.layers import load_layers
from redraw.psd import assemble, matte, reproject, save_psd, split_sides

H, W = 120, 200
SKIN = (230, 200, 190)


def layer(box, color, alpha=255):
    a = np.zeros((H, W, 4), np.uint8)
    y0, y1, x0, x1 = box
    a[y0:y1, x0:x1] = (*color, alpha)
    return a


class Reproject(unittest.TestCase):
    HAIR = (60, 40, 30)

    def over(self, L):
        c = np.full((H, W, 3), 255.0)
        for _, rgba in L:
            a = rgba[..., 3:4] / 255
            c = c * (1 - a) + rgba[..., :3] * a
        return c

    def test_small_errors_on_the_top_layer_are_fixed(self):
        pic = np.zeros((H, W, 3), np.uint8) + np.subtract(SKIN, 10)
        pic[:40] = np.add(self.HAIR, 10)
        out = dict(reproject([("face", layer((0, H, 0, W), SKIN)), ("front hair", layer((0, 40, 0, W), self.HAIR))], pic))
        self.assertTrue((out["front hair"][:40, :, :3] == pic[:40]).all())
        self.assertTrue((out["face"][40:, :, :3] == pic[40:]).all())
        self.assertTrue((out["face"][:40, :, :3] == SKIN).all())        # hidden: See-through's own pixels
        self.assertTrue((out["face"][..., 3] == 255).all())             # shapes unchanged

    def test_a_part_see_through_put_elsewhere_is_not_painted_in(self):
        pic = np.zeros((H, W, 3), np.uint8) + SKIN
        pic[50:53, 20:180] = (90, 80, 80)                               # a glasses rim the layers have 4 px lower
        out = dict(reproject([("face", layer((0, H, 0, W), SKIN))], pic))
        self.assertTrue((out["face"][50:53, :, :3] == SKIN).all())

    def test_see_through_hair_takes_the_fix_and_the_face_under_it_stays(self):
        mix = np.multiply(self.HAIR, 160 / 255) + np.multiply(SKIN, 95 / 255)       # what See-through gives there
        pic = (mix + np.tile(np.linspace(-15, 15, W), (H, 1))[..., None]).round().astype(np.uint8)
        L = reproject([("face", layer((0, H, 0, W), SKIN)), ("front hair", layer((0, 40, 0, W), self.HAIR, 160))], pic)
        self.assertLess(np.abs(self.over(L)[:40] - pic[:40]).max(), 1.5)
        self.assertTrue((L[0][1][:40, :, :3] == SKIN).all())

    def test_a_faint_lens_keeps_its_colour_and_the_face_under_it_takes_the_fix(self):
        pic = np.zeros((H, W, 3), np.uint8) + np.subtract(SKIN, 5)
        L = reproject([("face", layer((0, H, 0, W), SKIN)), ("eyewear", layer((20, 60, 40, 100), (250, 250, 250), 50))], pic)
        self.assertTrue((L[1][1][20:60, 40:100, :3] == 250).all())
        self.assertLess(np.abs(self.over(L) - pic).max(), 1.5)

    def test_irides_go_above_the_eye_whites(self):
        from redraw.psd import eyes_in_order
        L = [("face", 0), ("irides", 1), ("eyewhite", 2), ("eyelash", 3)]
        self.assertEqual([n for n, _ in eyes_in_order(L)], ["face", "eyewhite", "irides", "eyelash"])


class Sides(unittest.TestCase):
    def test_screen_left_is_the_characters_right(self):
        eyes = layer((40, 60, 20, 60), (0, 0, 0)) | layer((40, 60, 140, 180), (0, 0, 0))
        out = dict(split_sides("eyewhite", eyes, mid=100))
        self.assertEqual(sorted(out), ["eyewhite-l", "eyewhite-r"])
        self.assertTrue(out["eyewhite-r"][..., 3][:, :100].any() and not out["eyewhite-r"][..., 3][:, 100:].any())
        self.assertTrue(out["eyewhite-l"][..., 3][:, 100:].any() and not out["eyewhite-l"][..., 3][:, :100].any())

    def test_a_piece_crossing_the_middle_goes_whole_to_its_side(self):
        lash = layer((40, 45, 60, 110), (0, 0, 0))        # mostly left of 100
        out = dict(split_sides("eyelash", lash, mid=100))
        self.assertEqual(list(out), ["eyelash-r"])
        self.assertEqual(out["eyelash-r"][..., 3].sum(), lash[..., 3].sum())


class Matte(unittest.TestCase):
    def test_keeps_the_drawing_and_drops_the_skin(self):
        skin = np.zeros((H, W, 3), np.uint8) + SKIN
        part = layer((20, 100, 40, 160), SKIN)
        part[50:70, 80:120, :3] = (90, 30, 40)                       # the mouth
        part[30:35, 50:60, :3] = (234, 203, 193)                    # skin a little off: still skin
        a = matte(part, skin)[..., 3]
        self.assertTrue((a[50:70, 80:120] == 255).all())
        self.assertEqual(a[30:35, 50:60].max(), 0)
        self.assertEqual(a[:50].max(), 0)

    def test_dark_only_drops_glare(self):
        skin = np.zeros((H, W, 3), np.uint8) + SKIN
        part = layer((20, 100, 40, 160), SKIN)
        part[50:54, 80:120, :3] = (60, 30, 30)                       # the lash line
        part[30:40, 60:70, :3] = (255, 255, 255)                     # glare on the lens
        a = matte(part, skin, dark=True)[..., 3]
        self.assertTrue((a[50:54, 80:120] == 255).all())
        self.assertEqual(a[30:40, 60:70].max(), 0)

    def test_specks_far_from_the_drawing_are_dropped(self):
        skin = np.zeros((H, W, 3), np.uint8) + SKIN
        part = layer((10, 110, 10, 190), SKIN)
        part[50:70, 80:120, :3] = (90, 30, 40)
        part[15:17, 15:17, :3] = (90, 30, 40)                       # a 4-pixel speck
        a = matte(part, skin)[..., 3]
        self.assertEqual(a[15:17, 15:17].max(), 0)


class Assemble(unittest.TestCase):
    def stack(self):
        return [("face", layer((10, 110, 30, 170), SKIN)),
                ("mouth", layer((85, 88, 85, 115), (120, 40, 40))),
                ("eyewhite", layer((40, 50, 50, 80), (250, 250, 250)) | layer((40, 50, 120, 150), (250, 250, 250))),
                ("eyelash", layer((38, 41, 48, 82), (20, 10, 10)) | layer((38, 41, 118, 152), (20, 10, 10))),
                ("nose", layer((60, 70, 98, 102), (200, 150, 140))),
                ("front hair", layer((0, 30, 20, 180), (60, 40, 30)))]

    def test_names_and_order_for_psd2live(self):
        pic = np.zeros((H, W, 3), np.uint8) + SKIN
        eyes = layer((30, 56, 40, 160), SKIN); eyes[44:46, 50:80, :3] = eyes[44:46, 120:150, :3] = (40, 20, 20)
        mouth = layer((75, 105, 70, 130), SKIN); mouth[82:96, 85:115, :3] = (110, 30, 40)
        names = [n for n, _ in assemble(self.stack(), {"eyes": eyes, "mouth": mouth}, pic)]
        self.assertEqual(names, ["face", "mouth close", "mouth open", "eyewhite-r", "eyewhite-l", "eyelash-r", "eyelash-l",
                                 "eye close-r", "eye close-l", "nose", "front hair"])

    def test_forehead_changes_only_skin_hidden_by_the_bangs(self):
        pic = np.zeros((H, W, 3), np.uint8) + SKIN
        fore = layer((5, 56, 30, 170), (240, 210, 200))
        stack = self.stack()
        stack[-1] = ("front hair", layer((0, 45, 20, 180), (60, 40, 30)))  # long bangs over the eyes
        f = dict(assemble(stack, {"forehead": fore}, pic))["face"]
        self.assertTrue((f[15:42, 100, :3] == (240, 210, 200)).all())    # under the bangs: redrawn
        self.assertTrue((f[48:55, 100, :3] == SKIN).all())               # visible: the picture as it is
        self.assertTrue((f[38:45, 60, :3] == SKIN).all())                # under the bangs AND the eye: not taken

    def test_without_parts_only_the_sides_change(self):
        pic = np.zeros((H, W, 3), np.uint8) + SKIN
        names = [n for n, _ in assemble(self.stack(), {}, pic)]
        self.assertEqual(names, ["face", "mouth", "eyewhite-r", "eyewhite-l", "eyelash-r", "eyelash-l", "nose", "front hair"])


class Save(unittest.TestCase):
    def test_written_psd_reads_back(self):
        L = [("face", layer((10, 110, 30, 170), SKIN)), ("eyewhite-r", layer((40, 50, 50, 80), (250, 250, 250))),
             ("empty", np.zeros((H, W, 4), np.uint8)), ("eye close-r", layer((40, 45, 50, 80), (0, 0, 0)))]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.psd"
            save_psd(L, p)
            back = load_layers(p, (W, H))
        self.assertEqual([n for n, _ in back], ["face", "eyewhite-r", "eye close-r"])     # empty layers are left out
        self.assertTrue(np.array_equal(back[1][1], L[1][1]))


if __name__ == "__main__":
    unittest.main()
