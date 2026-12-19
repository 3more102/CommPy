"""Verify that Viterbi traceback never overwrites channel observations."""

import numpy as np
import pytest

from commpy.channelcoding.convcode import Trellis, viterbi_decode


@pytest.mark.parametrize("mode", ["hard", "unquantized", "soft"])
@pytest.mark.parametrize("readonly", [False, True])
def test_viterbi_tail_padding_preserves_received_codeword(mode, readonly):
    trellis = Trellis(np.array([2]), np.array([[0o7, 0o5]]))
    expected = np.array([1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0])
    # Independently encode with generator taps 111 and 101, starting at state 0.
    prev1 = np.r_[0, expected[:-1]]
    prev2 = np.r_[0, 0, expected[:-2]]
    bits = np.column_stack((expected ^ prev1 ^ prev2, expected ^ prev2)).ravel()
    if mode == "hard":
        received = bits.copy()
    else:
        received = (2 * bits - 1).astype(float) * (12 if mode == "soft" else 1)
    before = received.copy()
    received.flags.writeable = not readonly

    decoded = viterbi_decode(received, trellis, decoding_type=mode)

    np.testing.assert_array_equal(decoded, expected)
    np.testing.assert_array_equal(received, before)
