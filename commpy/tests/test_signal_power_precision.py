"""Power of ADC samples and constellation normalization."""
import unittest

import numpy as np

from commpy.modulation import Modem
from commpy.utilities import signal_power


class SignalPowerPrecision(unittest.TestCase):
    def test_adc_integer_samples_use_their_full_magnitude(self):
        for dtype, values in ((np.int16, [-32768, 32767]),
                              (np.uint16, [0, 65535]),
                              (np.int64, [-(2**63), 2**62])):
            with self.subTest(dtype=dtype):
                expected = sum(value * value for value in values) / len(values)
                self.assertAlmostEqual(
                    signal_power(np.array(values, dtype=dtype)) / expected,
                    1.0, places=14)

    def test_narrow_complex_samples_preserve_both_quadratures(self):
        samples = np.array([1e20 + 3e20j, -2e20j], dtype=np.complex64)
        # Widen the quantized sample components independently before squaring.
        expected = sum(float(x.real)**2 + float(x.imag)**2 for x in samples) / len(samples)
        self.assertAlmostEqual(signal_power(samples) / expected, 1.0, places=14)

    def test_modem_symbol_energy_uses_integer_constellation_power(self):
        symbols = np.array([-1000, 1000], dtype=np.int16)
        self.assertEqual(Modem(symbols).Es, 1000000.0)

    def test_nominal_qpsk_is_unchanged(self):
        samples = np.array([1 + 1j, -1 - 1j, -1 + 1j, 1 - 1j])
        self.assertAlmostEqual(signal_power(samples), 2.0, places=14)
