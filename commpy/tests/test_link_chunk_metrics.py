"""Deterministic accounting checks for the multi-chunk link simulation."""
import unittest

import numpy as np

from commpy.links import LinkModel


class ScriptedSISO:
    """A binary channel with a known error mask for each transmission."""

    nb_tx = 1
    noise_std = 0.0
    channel_gains = 1.0

    def __init__(self, masks):
        self.masks = iter(masks)

    def set_SNR_dB(self, snr, rate, energy):
        pass

    def propagate(self, symbols):
        return np.bitwise_xor(symbols, next(self.masks))


def run_link(masks, chunks):
    link = LinkModel(lambda bits: bits, ScriptedSISO(masks),
                     lambda bits, *_: bits, 1, (0, 1))
    return link.link_performance_full_metrics(
        [12], tx_max=len(masks), err_min=20, send_chunk=2,
        number_chunks_per_send=chunks,
    )


class LinkChunkMetrics(unittest.TestCase):
    def test_ber_counts_bits_across_all_chunks(self):
        ber, bit_errors, _, chunks = run_link(
            [[1, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 1]], chunks=3)
        np.testing.assert_array_equal(bit_errors, [[3, 1]])
        np.testing.assert_array_equal(chunks, [[3, 3]])
        np.testing.assert_allclose(ber, [4 / 12])

    def test_chunk_errors_count_each_affected_chunk(self):
        _, _, chunk_errors, _ = run_link(
            [[1, 0, 0, 0, 1, 1], [0, 0, 0, 0, 0, 1]], chunks=3)
        np.testing.assert_array_equal(chunk_errors, [[2, 1]])

    def test_single_chunk_reporting_is_unchanged(self):
        ber, bit_errors, chunk_errors, chunks = run_link(
            [[1, 0], [0, 0]], chunks=1)
        np.testing.assert_allclose(ber, [1 / 4])
        np.testing.assert_array_equal(bit_errors, [[1, 0]])
        np.testing.assert_array_equal(chunk_errors, [[1, 0]])
        np.testing.assert_array_equal(chunks, [[1, 1]])
