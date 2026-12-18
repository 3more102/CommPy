import operator
import unittest
import numpy as np
from commpy.channelcoding.gfields import GF


class FieldCompatibility(unittest.TestCase):
    def test_equal_length_elements_of_different_fields_cannot_mix(self):
        a, b = GF(2, 3), GF(3, 4)
        for operation in (operator.add, operator.mul):
            for left, right in ((a, b), (b, a)):
                with self.subTest(op=operation.__name__, left=left.m):
                    with self.assertRaisesRegex(ValueError, "same Galois field"):
                        operation(left, right)

    def test_same_field_operations_keep_binary_polynomial_arithmetic(self):
        # GF(8) primitive polynomial x^3+x+1 => x^3 = x+1.
        a = GF(np.array([2, 4]), 3)
        b = GF(np.array([4, 2]), 3)
        np.testing.assert_array_equal((a + b).elements, [6, 6])
        np.testing.assert_array_equal((a * b).elements, [3, 3])

    def test_unequal_lengths_still_fail_in_one_field(self):
        a, b = GF(2, 3), GF(np.array([2, 4]), 3)
        for operation in (operator.add, operator.mul):
            with self.assertRaises(ValueError):
                operation(a, b)
