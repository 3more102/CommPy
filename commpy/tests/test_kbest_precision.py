import itertools
import unittest

import numpy as np

from commpy.modulation import kbest


class KBestPrecision(unittest.TestCase):
    def test_full_search_matches_independent_mimo_oracle(self):
        for tag, h, y, constellation in (
            ("complex64", np.array([[1+1j, .5], [.25j, 1-.5j]], np.complex64),
             np.array([.6-1j, -1+.25j], np.complex64),
             np.array([1+1j, -1+1j, -1-1j, 1-1j], np.complex64)),
            ("real channel with complex symbols", np.array([[1., .2], [.3, 2.]]),
             np.array([-.8, 1.8]), np.array([-1+1j, 1+1j])),
            ("real control", np.array([[1., .2], [.3, 2.]]),
             np.array([.85, -1.8]), np.array([-1., 1.])),
        ):
            with self.subTest(tag=tag):
                candidates = np.array(list(itertools.product(constellation, repeat=2)))
                delta = y[:, None] - h @ candidates.T
                expected = candidates[np.argmin(np.sum(np.abs(delta)**2, axis=0))]
                np.testing.assert_array_equal(kbest(y, h, constellation, len(candidates)),
                                              expected)
