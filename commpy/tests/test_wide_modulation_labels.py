"""Regressions for fixed-width NumPy bits used as constellation labels."""

import unittest

from numpy import arange, array, int8, int64, uint8
from numpy.testing import assert_array_equal

from commpy.modulation import QAMModem
from commpy.utilities import bitarray2dec, dec2bitarray


class TestWideModulationLabels(unittest.TestCase):
    def check_wide_bits(self, dtype):
        label = (1 << 79) | (1 << 64) | 37
        bits = array([int(bit) for bit in format(label, "080b")], dtype=dtype)
        result = bitarray2dec(bits)
        self.assertEqual(result, label)
        self.assertIs(type(result), int)

    def test_decode_int8(self):
        self.check_wide_bits(int8)

    def test_decode_uint8(self):
        self.check_wide_bits(uint8)

    def test_decode_int64(self):
        self.check_wide_bits(int64)

    def check_qam(self, order):
        modem = QAMModem(order)
        bits = dec2bitarray(arange(order), modem.num_bits_symbol)
        self.assertEqual(bits.dtype, int8)
        symbols = modem.modulate(bits)
        assert_array_equal(symbols, modem.constellation)
        assert_array_equal(modem.demodulate(symbols, "hard"), bits)

    def test_qam_16(self):
        self.check_qam(16)

    def test_qam_256(self):
        self.check_qam(256)

    def test_qam_1024(self):
        self.check_qam(1024)
