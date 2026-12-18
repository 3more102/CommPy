"""Zadoff-Chu cyclic-shift invariants at the generator entry point."""
import unittest

import numpy as np

from commpy.sequences import zcsequence


class ZadoffChuCyclicShift(unittest.TestCase):
    def test_equivalent_shifts_match_for_odd_and_even_lengths(self):
        for length, root in ((63, 5), (64, 3)):
            for shift in (0, 7, -7, np.int64(2**60 + 3), -(2**60 + 3), 10**400 + 7):
                with self.subTest(length=length, shift=shift):
                    reduced = int(shift) % length
                    n = np.arange(length)
                    # Evaluate the phase independently as a bounded integer
                    # residue, avoiding large floating point arguments.
                    phase = (root * n * (n + length % 2 + 2 * reduced)) % (2 * length)
                    expected = np.exp(-1j * np.pi * phase / length)
                    actual = zcsequence(root, length, q=shift)
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)

    def test_fractional_shift_still_rejected(self):
        with self.assertRaises(ValueError):
            zcsequence(3, 64, q=-0.5)


if __name__ == '__main__':
    unittest.main()
