"""Best-first detector uses one search level per transmitted symbol."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from commpy.modulation import best_first_detector


@pytest.mark.parametrize("n_tx", [2, 3, 4])
@pytest.mark.parametrize("extra_rx", [1, 2])
def test_extra_receive_dimensions_do_not_create_search_levels(n_tx, extra_rx):
    rng = np.random.default_rng(721)
    h = np.diag(np.arange(1, n_tx + 1, dtype=float))
    h[0, -1] = 0.2
    tx = np.where(np.arange(n_tx) % 2 == 0, 1, -1)
    y = h @ tx + 0.2

    # Add receive dimensions orthogonal to the signal and mix all rows with
    # a complex unitary transform. Their noise contributes the same constant
    # to every possible symbol vector's distance, so the LLRs cannot change.
    n_rx = n_tx + extra_rx
    mixer = rng.normal(size=(n_rx, n_rx)) + 1j * rng.normal(size=(n_rx, n_rx))
    q, _ = np.linalg.qr(mixer)
    h_tall = q[:, :n_tx] @ h
    y_tall = q @ np.r_[y, np.arange(extra_rx) + 10]

    def demode(x):
        return (x > 0).astype(int)

    kwargs = dict(stack_size=(128,) * (n_tx - 1), noise_var=1, demode=demode, llr_max=100)
    expected = best_first_detector(y, h, [-1, 1], **kwargs)
    actual = best_first_detector(y_tall, h_tall, [-1, 1], **kwargs)

    assert expected.shape == actual.shape == (n_tx,)
    assert np.all(np.isfinite(expected)) and np.all(expected != 0)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
