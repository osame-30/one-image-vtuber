import unittest
import numpy as np
from finish.parts import find_parts, rect_of, rest_change


def L(name, role, bounds, i=None):
    return {"id": i or name, "name": name, "role": role, "bounds": list(map(float, bounds))}


class FindParts(unittest.TestCase):
    def test_see_through_names(self):   # tml: ears-l / ears-r, one face layer
        m = find_parts([L("face", "face", (872, 180, 1174, 512)), L("ears-r", "ears", (858, 357, 919, 445)),
                        L("ears-l", "ears", (1122, 356, 1184, 445)), L("front hair", "front_hair", (754, 68, 1292, 582))])
        self.assertEqual(m.face["name"], "face")
        self.assertEqual([e["name"] for e in m.ears], ["ears-r", "ears-l"])   # viewer left first
        self.assertEqual(m.lines, {})
        self.assertEqual(m.notes, [])

    def test_existing_lines_by_position(self):   # ours: the contour beside each ear is already its own layer
        m = find_parts([L("face", "face", (677, 295, 1442, 1234)), L("face line", "face", (697, 767, 1353, 1236)),
                        L("face line ear_r", "face", (701, 797, 820, 1018)), L("face line ear_l", "face", (1346, 767, 1425, 987)),
                        L("ear_r", "ears", (659, 796, 813, 1018)), L("ear_l", "ears", (1349, 741, 1492, 988))])
        self.assertEqual(m.lines["L"]["name"], "face line ear_r")
        self.assertEqual(m.lines["R"]["name"], "face line ear_l")

    def test_no_ears(self):   # kirishima-mio: ears are in the hair
        m = find_parts([L("face", "face", (827, 89, 1213, 482))])
        self.assertEqual(m.ears, [])
        self.assertTrue(any("耳" in n for n in m.notes))

    def test_one_merged_ear_layer(self):   # raw See-through: both ears in one layer
        m = find_parts([L("face", "face", (0, 0, 100, 100)), L("ears", "ears", (-10, 40, 110, 60))])
        self.assertEqual(m.ears, [])
        self.assertTrue(any("1 枚" in n for n in m.notes))

    def test_no_face(self):
        self.assertIsNone(find_parts([L("hair", "back_hair", (0, 0, 9, 9))]).face)


class RectOf(unittest.TestCase):
    def test_pads_and_rounds(self):
        self.assertEqual(rect_of([L("a", "face", (100, 200, 300, 400))], pad=0.5), (50, 150, 301, 301))


class RestChange(unittest.TestCase):
    def test_same_is_ok(self):
        a = np.zeros((10, 10, 4), np.uint8)
        self.assertEqual(rest_change(a, a.copy()), "")

    def test_change_outside_a_seam_fails(self):
        a = np.zeros((10, 10, 4), np.uint8); b = a.copy(); b[5, 5, 0] = 1
        self.assertIn("1 画素", rest_change(a, b))

    def test_noise_allows_a_level_of_one(self):   # the regenerated glasses resample by 1 level
        a = np.zeros((10, 10, 4), np.uint8); b = a.copy(); b[5, 5, 0] = 1
        self.assertEqual(rest_change(a, b, noise=1), "")
        b[5, 5, 0] = 2
        self.assertIn("1 画素", rest_change(a, b, noise=1))

    def test_small_change_on_a_seam_is_ok(self):
        a = np.zeros((10, 10, 4), np.uint8); b = a.copy(); b[5, 5, 0] = 40
        self.assertEqual(rest_change(a, b, seams=[(4, 4, 6, 6)]), "")

    def test_big_change_on_a_seam_fails(self):
        a = np.zeros((10, 10, 4), np.uint8); b = a.copy(); b[4:7, 4:7, 0] = 200    # 9 pixels
        self.assertIn("境目", rest_change(a, b, seams=[(4, 4, 6, 6)]))

    def test_a_speck_on_a_seam_is_ok(self):
        a = np.zeros((10, 10, 4), np.uint8); b = a.copy(); b[5, 5, 0] = 200; b[4, 6, 0] = 129
        self.assertEqual(rest_change(a, b, seams=[(4, 4, 6, 6)]), "")


if __name__ == "__main__":
    unittest.main()
