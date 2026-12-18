import unittest
import numpy as np
from commpy.filters import rectfilter


class RectangularPulse(unittest.TestCase):
    def test_one_symbol_support_on_even_and_odd_grids(self):
        for n, period, rate, expected in (
            (8, 1., 4., [0, 0, 1, 1, 1, 1, 0, 0]),
            (8, .5, 4., [0, 0, 0, 1, 1, 0, 0, 0]),
            (7, 1., 4., [0, 0, 1, 1, 1, 1, 0]),
        ):
            with self.subTest(n=n, period=period):
                t, h = rectfilter(n, period, rate)
                np.testing.assert_array_equal(t, (np.arange(n) - n/2) / rate)
                np.testing.assert_array_equal(h, expected)

    def test_capture_within_pulse_keeps_unit_taps(self):
        np.testing.assert_array_equal(rectfilter(4, 2., 4.)[1], np.ones(4))

    def test_invalid_period_or_rate(self):
        for ts, fs in ((0., 4.), (-1., 4.), (np.inf, 4.),
                       (1., 0.), (1., -4.), (1., np.nan)):
            with self.subTest(ts=ts, fs=fs), self.assertRaises(ValueError):
                rectfilter(4, ts, fs)
