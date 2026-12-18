import unittest

import numpy as np

from commpy.filters import rcosfilter, rrcosfilter


class FilterLimitTests(unittest.TestCase):
    def test_rounded_raised_cosine_singular_samples(self):
        _, pulse = rcosfilter(15, 1, 0.7, 10)
        np.testing.assert_allclose(pulse[[4, 11]], [0.5, 0.5], rtol=0, atol=1e-13)

    def test_rounded_root_raised_cosine_singular_samples(self):
        _, pulse = rrcosfilter(15, 1, 1.4, 10)
        np.testing.assert_allclose(pulse[[4, 11]], [1, 1], rtol=0, atol=1e-13)

    def test_zero_rolloff_matches_sinc(self):
        for function in (rcosfilter, rrcosfilter):
            with self.subTest(function=function.__name__):
                time, pulse = function(16, 0, 1, 10)
                np.testing.assert_allclose(pulse, np.sinc(time), atol=1e-13)
