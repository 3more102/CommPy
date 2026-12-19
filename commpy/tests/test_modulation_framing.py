"""Bit framing at the public PSK/QAM modulator entry point."""
import unittest

import numpy as np

from commpy.modulation import Modem, PSKModem, QAMModem


class ModulationFramingTests(unittest.TestCase):
    def test_partial_symbols_are_rejected_instead_of_mapped_as_full_symbols(self):
        for modem in (PSKModem(8), QAMModem(16)):
            for n in (modem.num_bits_symbol - 1, modem.num_bits_symbol + 1):
                with self.subTest(bits_per_symbol=modem.num_bits_symbol, size=n):
                    with self.assertRaisesRegex(ValueError, "complete symbols"):
                        modem.modulate(np.ones(n, dtype=int))

    def test_empty_input_preserves_constellation_dtype(self):
        for modem in (QAMModem(16), Modem(np.array([0, 1], dtype=np.int16),
                                         reorder_as_gray=False)):
            with self.subTest(dtype=modem.constellation.dtype):
                empty = modem.modulate([])
                self.assertEqual(empty.shape, (0,))
                self.assertEqual(empty.dtype, modem.constellation.dtype)

    def test_multiple_complete_symbols_use_msb_first_labels(self):
        for modem in (PSKModem(8), QAMModem(16), QAMModem(64)):
            b = modem.num_bits_symbol
            expected = [0, 1, 2**(b-1), 2**b-1]
            bits = tuple((n >> shift) & 1 for n in expected for shift in range(b-1, -1, -1))
            with self.subTest(bits_per_symbol=b):
                symbols = modem.modulate(bits)
                np.testing.assert_array_equal(symbols, modem.constellation[expected])
                np.testing.assert_array_equal(modem.demodulate(symbols, "hard"), bits)
