"""Regression for exact finite-field exponent-to-tuple conversion."""
import unittest
from numpy import arange, array, dtype, int64, sort
from numpy.testing import assert_array_equal
from commpy.channelcoding.gfields import GF


def polynomial_multiply(a, b, modulus):
    """Independent arbitrary-precision carryless product and long division."""
    product = 0
    while b:
        if b & 1:
            product ^= a
        a <<= 1
        b >>= 1
    while product.bit_length() >= modulus.bit_length():
        product ^= modulus << (product.bit_length() - modulus.bit_length())
    return product


def reference_power(exponent, modulus):
    value, generator = 1, 2
    # GF(2)'s generator alpha = x mod (x+1) = 1.
    if generator.bit_length() >= modulus.bit_length():
        generator ^= modulus
    while exponent:
        if exponent & 1:
            value = polynomial_multiply(value, generator, modulus)
        generator = polynomial_multiply(generator, generator, modulus)
        exponent >>= 1
    return value


class TestPowerConversion(unittest.TestCase):
    def test_all_small_powers_including_wrap(self):
        for m in range(1, 11):
            with self.subTest(m=m):
                exponents = arange(2**m, dtype=int64)
                field = GF(exponents, m)
                expected = [reference_power(int(e), int(field.prim_poly))
                            for e in exponents]
                assert_array_equal(field.power_to_tuple().elements, expected)

    def test_large_powers_order_and_duplicates(self):
        for m in range(11, 17):
            period = 2**m - 1
            exponents = array([period, 64, 63, 62, 0, 1, 65, period-1, 64,
                               period//2, period//3, 130, 256, 511], dtype=int64)
            with self.subTest(m=m):
                field = GF(exponents, m)
                expected = [reference_power(int(e), int(field.prim_poly))
                            for e in exponents]
                assert_array_equal(field.power_to_tuple().elements, expected)
                assert_array_equal(field.elements, exponents)

    def test_generator_orbit_covers_every_nonzero_element(self):
        for m in range(1, 17):
            with self.subTest(m=m):
                exponents = arange(2**m-1, dtype=int64)
                actual = GF(exponents, m).power_to_tuple().elements
                assert_array_equal(sort(actual), arange(1, 2**m, dtype=int64))
                self.assertEqual(GF(2**m-1, m).power_to_tuple().elements[0], 1)

    def test_roundtrip_nonzero_elements(self):
        for m in range(1, 9):
            with self.subTest(m=m):
                values = arange(1, 2**m, dtype=int64)
                exponents = GF(values, m).tuple_to_power()
                assert_array_equal(exponents.power_to_tuple().elements, values)

    def test_integer_input_dtypes_and_scalar(self):
        for kind in ("int8", "int16", "int32", "int64", "uint8", "uint16"):
            with self.subTest(dtype=kind):
                values = array([0, 1, 62, 63, 64, 127], dtype=kind)
                field = GF(values, 7)
                expected = [reference_power(int(e), int(field.prim_poly))
                            for e in values]
                actual = field.power_to_tuple().elements
                assert_array_equal(actual, expected)
                self.assertEqual(actual.dtype, dtype(int))
        assert_array_equal(GF(64, 7).power_to_tuple().elements,
                           [reference_power(64, 137)])

    def test_negative_exponent_still_rejected(self):
        with self.assertRaises(ValueError):
            GF(array([-1]), 6).power_to_tuple()


if __name__ == "__main__":
    unittest.main()
