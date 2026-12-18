"""Discrete-time frequency offset must be periodic in the sample rate."""
import unittest

import numpy as np

from commpy.impairments import add_frequency_offset


class FrequencyOffsetAlias(unittest.TestCase):
    def test_large_aliases_preserve_the_sample_phasor(self):
        rate = 8.0
        samples = np.array([1 + 2j, -3j, 2 - 1j, -2, 0, 1, 2j, 4] * 3)
        for sign in (1, -1):
            # The independent oracle uses exact quarter-cycle phasors:
            # +/- one quarter of the normalized sampling frequency.
            expected = samples * (1j * sign) ** (np.arange(len(samples)) % 4)
            for periods in (0, 2**40, 2**49):
                with self.subTest(sign=sign, periods=periods):
                    offset = sign * (periods * rate + rate / 4)
                    np.testing.assert_allclose(add_frequency_offset(samples, rate, offset),
                                               expected, rtol=0, atol=1e-13)

    def test_invalid_rates_and_offsets_are_rejected(self):
        for rate, offset in ((0.0, 1.0), (-8.0, 1.0), (np.inf, 1.0), (8.0, np.nan),
                             (8.0, np.inf), (8.0, -np.inf)):
            with self.subTest(rate=rate, offset=offset), self.assertRaises(ValueError):
                add_frequency_offset(np.ones(4), rate, offset)
