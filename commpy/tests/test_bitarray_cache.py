import unittest
import numpy as np

from commpy.utilities import dec2bitarray, decimal2bitarray


class BitarrayCache(unittest.TestCase):
    def test_direct_calls_never_share_mutable_storage(self):
        first = decimal2bitarray(9, 5)
        second = decimal2bitarray(9, 5)
        first[:] = 0
        np.testing.assert_array_equal(second, [0, 1, 0, 0, 1])
        np.testing.assert_array_equal(decimal2bitarray(9, 5), [0, 1, 0, 0, 1])

    def test_mutating_cached_conversion_cannot_change_bulk_symbol_encoding(self):
        decimal2bitarray(6, 4)[0] = 1
        np.testing.assert_array_equal(dec2bitarray([6, 1], 4), [0, 1, 1, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(dec2bitarray(6, 4), [0, 1, 1, 0])

    def test_valid_bits_and_dtype_preserved(self):
        result = decimal2bitarray(15, 4)
        np.testing.assert_array_equal(result, [1, 1, 1, 1])
        self.assertEqual(result.dtype, np.int8)
