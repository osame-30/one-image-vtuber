import unittest

from finish.review import frame, poses


def L(role, *b):
    return {"role": role, "bounds": list(b)}


class Frame(unittest.TestCase):
    def test_face_layer_sets_the_frame(self):
        x, y, w, h = frame([L("face", 400, 300, 600, 560), L("irides", 440, 400, 560, 430)])
        self.assertEqual(w, 400)                       # twice the face width: room to turn
        self.assertEqual(x + w / 2, 500)               # centred on the face
        self.assertTrue(y < 300 and y + h > 560)       # the whole face is inside

    def test_oversized_face_layer_falls_back_to_the_eyes(self):
        # See-through gave a "face" as big as the canvas: frame on the eyes, not on it
        x, y, w, h = frame([L("face", 0, 0, 2000, 3000), L("irides", 900, 420, 950, 450), L("irides", 1050, 420, 1100, 450)])
        self.assertLess(w, 1000)
        self.assertTrue(x < 900 and x + w > 1100)
        self.assertTrue(y < 420 and y + h > 450)

    def test_no_layers(self):
        self.assertIsNone(frame([]))

    def test_poses_cover_nine_directions_eyes_and_mouth(self):
        ps = poses(30, 20)
        self.assertEqual(len(ps), 11)
        self.assertIn(("右下", {"ParamAngleX": 30, "ParamAngleY": -20}), ps)


if __name__ == "__main__":
    unittest.main()
