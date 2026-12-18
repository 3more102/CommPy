import unittest

import numpy as np

from commpy.modulation import ofdm_rx, ofdm_tx


class OfdmTests(unittest.TestCase):
    def setUp(self):
        self.symbols = np.array([[1+1j, -3-1j], [-2+2j, 2+1j],
                                 [3-1j, 6+1j], [4+2j, -1-4j]])
        freq = np.zeros((8, 2), dtype=complex)
        freq[[6, 7, 1, 2]] = self.symbols
        self.time = np.fft.ifft(freq, axis=0)

    def test_transmit_bins_and_prefix(self):
        for cp in (0, 2):
            with self.subTest(cp=cp):
                expected = np.vstack([self.time[8-cp:], self.time]).T.ravel()
                np.testing.assert_allclose(ofdm_tx(self.symbols, 8, 4, cp), expected, atol=1e-12)

    def test_receive_independent_waveform(self):
        for cp in (0, 2):
            with self.subTest(cp=cp):
                signal = np.vstack([self.time[8-cp:], self.time]).T.ravel()
                np.testing.assert_allclose(ofdm_rx(signal, 8, 4, cp), self.symbols, atol=1e-12)
