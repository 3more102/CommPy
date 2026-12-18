"""Single-check reference for sum-product LDPC updates with erasures."""
import unittest
import warnings

import numpy as np
from scipy.sparse import csc_matrix

from commpy.channelcoding.ldpc import ldpc_bp_decode


class SumProductErasures(unittest.TestCase):
    def test_one_zero_input_receives_extrinsic_information(self):
        self.check_exact_update([0.0, -2.0, 3.0])

    def test_two_zero_inputs_do_not_create_nan_messages(self):
        self.check_exact_update([0.0, -2.0, 0.0, 3.0])

    def test_nonzero_input_control(self):
        self.check_exact_update([2.0, -2.0, 3.0])

    def test_overlapping_checks_sum_their_own_extrinsic_messages(self):
        self.check_exact_update([0.0, 2.25, -2.0, 3.0, 4.0], [
            [1, 0, 1, 1, 0],
            [0, 1, 1, 0, 1],
        ])

    def check_exact_update(self, values, checks=None):
        llrs = np.array(values)
        if checks is None:
            checks = np.ones((1, len(llrs)))
        parity = np.asarray(checks)
        params = {"parity_check_matrix": csc_matrix(parity), "n_vnodes": len(llrs)}
        transformed = np.tanh(llrs / 2)
        expected = llrs.copy()
        for row in parity:
            connected = np.flatnonzero(row)
            for i in connected:
                other = connected[connected != i]
                expected[i] += 2 * np.arctanh(np.prod(transformed[other]))
        # Initial hard word fails parity, so the update must run.
        self.assertTrue(np.any(parity @ np.signbit(llrs) % 2))
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            bits, updated = ldpc_bp_decode(llrs, params, "SPA", 1)
        self.assertTrue(np.isfinite(updated).all())
        np.testing.assert_allclose(updated, expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(bits, np.signbit(expected))
