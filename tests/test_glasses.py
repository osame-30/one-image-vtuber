import unittest
import numpy as np
from finish.glasses import blob, find, target


class Target(unittest.TestCase):
    def test_rest_pose_stays(self):
        e0 = ((100, 200), (200, 200))
        self.assertEqual(target(e0, e0, (150, 210, 180)), (150, 210, 180))

    def test_turn_follows_the_eyes_and_narrows(self):
        e0 = ((100, 200), (200, 200))
        e = ((130, 190), (210, 194))          # eyes 80 apart (0.8), midpoint (170, 192)
        cx, cy, w = target(e, e0, (155, 210, 180))
        self.assertAlmostEqual(cx, 170 + 5 * 0.8)
        self.assertAlmostEqual(cy, 192 + 10)
        self.assertAlmostEqual(w, 144)


class Blob(unittest.TestCase):
    def test_center_and_width(self):
        a = np.zeros((10, 20), bool); a[2:4, 5:9] = True
        self.assertEqual(blob(a), (6.5, 2.5, 4.0))
        self.assertIsNone(blob(np.zeros((3, 3), bool)))


def L(name, role, bounds):
    return {"id": name, "name": name, "role": role, "bounds": list(map(float, bounds))}


class Find(unittest.TestCase):
    EYES = [L("eyewhite-l", "eyewhite", (572, 367, 673, 407)), L("eyewhite-r", "eyewhite", (386, 386, 484, 429))]

    def test_one_eyewear_and_eyes_screen_left_first(self):
        (ew, eyes), note = find([L("eyewear", "eyewear", (353, 344, 702, 487))] + self.EYES)
        self.assertEqual((ew["name"], [e["name"] for e in eyes], note), ("eyewear", ["eyewhite-r", "eyewhite-l"], ""))

    def test_no_glasses_or_several(self):
        self.assertEqual(find(self.EYES), (None, ""))
        two = [L("glasses_r", "eyewear", (0, 0, 1, 1)), L("glasses_l", "eyewear", (2, 0, 3, 1))]
        self.assertIn("2 枚", find(two + self.EYES)[1])


if __name__ == "__main__":
    unittest.main()
