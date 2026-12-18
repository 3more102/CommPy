"""Binary channel probability endpoints and erasure representation."""
import unittest
from unittest.mock import patch

import numpy as np

from commpy.channels import bec, bsc


class BinaryChannelEndpoints(unittest.TestCase):
    def test_erasure_sentinel_survives_bit_storage_types(self):
        for dtype in (np.bool_, np.uint8, np.uint64, np.int8):
            with self.subTest(dtype=dtype):
                bits = np.array([0, 1, 0, 1], dtype=dtype)
                with patch("commpy.channels.random", return_value=np.array([0.1, 0.7, 0.8, 0.2])):
                    observed = bec(bits, 0.5)
                np.testing.assert_array_equal(observed, [-1, 1, 0, -1])
                np.testing.assert_array_equal(bits, [0, 1, 0, 1])

    def test_zero_probability_keeps_bits_even_if_uniform_draw_is_zero(self):
        bits = np.array([1, 0], dtype=np.int8)
        for channel in (bec, bsc):
            with self.subTest(channel=channel.__name__), patch(
                "commpy.channels.random", return_value=np.array([0.0, 0.4])
            ):
                np.testing.assert_array_equal(channel(bits, 0), bits)

    def test_certain_events_apply_at_every_draw(self):
        bits = np.array([1, 0], dtype=np.int8)
        with patch("commpy.channels.random", return_value=np.array([0.0, np.nextafter(1.0, 0)])):
            np.testing.assert_array_equal(bec(bits, 1), [-1, -1])
            np.testing.assert_array_equal(bsc(bits, 1), [0, 1])
