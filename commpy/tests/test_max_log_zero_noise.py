"""Zero-noise max-log metrics retain zero evidence for exact ties."""

from itertools import product

import numpy as np
import pytest

from commpy.modulation import kbest, max_log_approx


@pytest.mark.parametrize('entry', ['direct', 'kbest'])
@pytest.mark.parametrize('observation', [-2.0, 0.0, 2.0])
@pytest.mark.parametrize('variance', [0.0, 0.5])
def test_max_log_preserves_tied_bit_in_channel_null(entry, observation, variance):
    # The second stream is invisible; its two bit values give equal distances.
    # In the visible stream the distances to -1 and +1 are exactly known.
    channel = np.array([[1., 0.], [0., 0.]])
    received = np.array([observation, 0.])
    constellation = np.array([-1., 1.])
    points = np.array(list(product(constellation, repeat=2))).T

    def demap(symbols):
        return (symbols > 0).astype(int)

    if variance == 0:
        visible_llr = {-2.0: np.inf, 0.0: 0.0, 2.0: -np.inf}[observation]
    else:
        visible_llr = ((observation - 1)**2 - (observation + 1)**2) / (2 * variance)
    expected = np.array([visible_llr, 0.0])

    with np.errstate(divide='raise', invalid='raise'):
        if entry == 'direct':
            actual = max_log_approx(received, channel, variance, points, demap)
        else:
            actual = kbest(received, channel, constellation, 4, variance, 'soft', demap)

    np.testing.assert_array_equal(actual, expected)
