import unittest
import numpy as np

from commpy.utilities import euclid_dist


class EuclideanDistance(unittest.TestCase):
    def test_integral_samples_never_wrap_or_lose_a_unit_difference(self):
        for dtype, first, second, want in (
            (np.uint8, [0, 255], [255, 0], 130050),
            (np.int16, [-30000], [30000], 3600000000),
            (np.int64, [2**63 - 1], [2**63 - 2], 1),
            (np.int64, [-2**63], [2**63 - 1], (2**64 - 1)**2),
        ):
            with self.subTest(dtype=dtype, first=first, second=second):
                self.assertEqual(euclid_dist(np.array(first, dtype=dtype),
                                             np.array(second, dtype=dtype)), want)

    def test_floating_samples_and_empty_control(self):
        self.assertAlmostEqual(euclid_dist(np.array([0.25, -1.5]),
                                           np.array([0.75, 0.5])), 4.25)
        self.assertEqual(euclid_dist(np.array([], dtype=np.uint8),
                                     np.array([], dtype=np.uint8)), 0)
