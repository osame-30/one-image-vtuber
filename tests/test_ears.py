import unittest
import numpy as np
from finish.ears import visible_width


class VisibleWidth(unittest.TestCase):
    def test_mean_width_not_covered_by_the_face(self):
        ear = np.zeros((10, 20), bool); ear[2:8, 2:10] = True     # 6 rows, 8 px wide
        face = np.zeros((10, 20), bool); face[:, 6:] = True        # covers the inner 4 px
        self.assertEqual(visible_width(ear, face), 4.0)

    def test_hidden_or_missing_ear(self):
        ear = np.zeros((10, 20), bool); ear[2:8, 2:10] = True
        self.assertEqual(visible_width(ear, np.ones((10, 20), bool)), 0.0)
        self.assertEqual(visible_width(np.zeros((10, 20), bool), np.zeros((10, 20), bool)), 0.0)


if __name__ == "__main__":
    unittest.main()
