import unittest
import numpy as np
from commpy.channelcoding.interleavers import RandInterlv


class InterleaverBlockSize(unittest.TestCase):
    def test_mismatched_block_sizes_are_rejected_in_both_directions(self):
        interleaver = RandInterlv(4, 17)
        for size in (3, 5):
            for transform in (interleaver.interlv, interleaver.deinterlv):
                with self.subTest(size=size, transform=transform.__name__):
                    with self.assertRaisesRegex(ValueError, "block length"):
                        transform(np.arange(size))

    def test_round_trip_and_dtype_use_the_original_permutation(self):
        data = np.array([0, 11, -5, 9], dtype=np.int16)
        interleaver = RandInterlv(len(data), 17)
        expected = data[np.random.RandomState(17).permutation(len(data))]
        np.testing.assert_array_equal(interleaver.interlv(data), expected)
        got = interleaver.deinterlv(expected)
        np.testing.assert_array_equal(got, data)
        self.assertEqual(got.dtype, data.dtype)

    def test_empty_block(self):
        interleaver = RandInterlv(0, 17)
        data = np.array([], dtype=np.int8)
        np.testing.assert_array_equal(interleaver.deinterlv(interleaver.interlv(data)), data)
