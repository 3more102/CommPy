"""Regression checks for the ownership of receiver LLR buffers."""
from pathlib import Path
from unittest import TestCase

import numpy as np

from commpy.channelcoding.ldpc import get_ldpc_code_params, ldpc_bp_decode


class LDPCInputOwnership(TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parent.parent / "designs/ldpc/gallager/96.33.964.txt"
        self.params = get_ldpc_code_params(str(path))

    def assert_decodes_without_modifying(self, rx, algorithm):
        original = rx.copy()
        expected = ldpc_bp_decode(np.clip(original, -500, 500), self.params, algorithm, 5)
        actual = ldpc_bp_decode(rx, self.params, algorithm, 5)
        np.testing.assert_array_equal(rx, original)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(actual[1].dtype, expected[1].dtype)
        self.assertFalse(np.shares_memory(rx, actual[1]))

    def test_writable_receiver_input_is_unchanged(self):
        rx = np.full(self.params["n_vnodes"], 1_000, dtype=np.float32)
        rx[5] = -1_000
        self.assert_decodes_without_modifying(rx, "MSA")

    def test_read_only_receiver_input_is_accepted(self):
        rx = np.full(self.params["n_vnodes"], 1_000, dtype=np.float64)
        rx[5] = -1_000
        rx.flags.writeable = False
        self.assert_decodes_without_modifying(rx, "SPA")
        self.assertFalse(rx.flags.writeable)

    def test_interleaved_read_view_does_not_modify_parent_buffer(self):
        storage = np.full(2 * self.params["n_vnodes"], 1_000, dtype=np.float64)
        storage[10] = -1_000
        original = storage.copy()
        self.assert_decodes_without_modifying(storage[::2], "MSA")
        np.testing.assert_array_equal(storage, original)
