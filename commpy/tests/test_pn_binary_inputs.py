import unittest

import numpy as np

from commpy.sequences import pnsequence


class PnInputTests(unittest.TestCase):
    def test_rejects_nonbinary_before_narrowing(self):
        for bad in (2, -1, 256, 0.5, "2"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "pn_seed"):
                    pnsequence(3, [1, 0, bad], [1, 0, 1], 7)
                with self.assertRaisesRegex(ValueError, "pn_mask"):
                    pnsequence(3, [1, 0, 1], [1, 0, bad], 7)

    def test_binary_string_and_one_shot_input(self):
        expected = [1, 0, 1, 0, 0, 1, 1]
        np.testing.assert_array_equal(pnsequence(3, "101", "101", 7), expected)
        np.testing.assert_array_equal(
            pnsequence(3, iter([True, False, True]), (v for v in [1, 0, 1]), 7),
            expected,
        )
