import unittest

import numpy as np

from commpy.modulation import PSKModem


class SoftLikelihoodTests(unittest.TestCase):
    def test_bpsk_high_snr_outside_constellation(self):
        with np.errstate(invalid="ignore"):
            actual = PSKModem(2).demodulate(np.array([2+0j, -2+0j]), 'soft', .001)
        np.testing.assert_allclose(actual, [-8000, 8000])

    def test_qpsk_moderate_noise_matches_direct_probability(self):
        modem = PSKModem(4)
        x = np.array([.4+.8j, -.2-.3j])
        p = np.exp(-np.abs(x[:, None]-modem.constellation)**2/.7)
        expected = np.column_stack([np.log(p[:, 2:].sum(1)/p[:, :2].sum(1)),
                                    np.log(p[:, 1::2].sum(1)/p[:, ::2].sum(1))])
        np.testing.assert_allclose(modem.demodulate(x, 'soft', .7), expected.ravel())

    def test_invalid_noise_rejected_only_in_soft_mode(self):
        modem = PSKModem(2)
        for noise in (0, -1, np.nan, np.inf):
            with self.subTest(noise=noise), self.assertRaises(ValueError):
                modem.demodulate(np.array([1]), 'soft', noise)
        self.assertEqual(modem.demodulate(np.array([1]), 'hard').size, 1)
