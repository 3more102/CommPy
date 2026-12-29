# Authors: CommPy contributors
# License: BSD 3-Clause
import unittest
import warnings

import numpy as np
from commpy.channels import SISOFlatChannel


class SisoFadingVarianceTest(unittest.TestCase):
    def test_normalized_roundoff(self):
        for fraction in (0.125, 0.25, 0.5, 0.75, 0.875):
            for phase in (0.0, 0.23, 0.91, 2.5):
                mean = np.sqrt(fraction) * np.exp(1j * phase)
                with self.subTest(fraction=fraction, phase=phase):
                    channel = SISOFlatChannel(0, (mean, 1 - fraction))
                    self.assertEqual(channel.fading_param, (mean, 1 - fraction))
                    self.assertAlmostEqual(channel.k_factor, fraction / (1 - fraction))

    def test_negative_variance(self):
        for mean in (1.25, -1.25, 1.25j):
            with self.subTest(mean=mean):
                channel = SISOFlatChannel()
                previous = channel.fading_param
                with self.assertRaises(ValueError):
                    channel.fading_param = mean, 1 - abs(mean)**2
                self.assertEqual(channel.fading_param, previous)

    def test_nonreal_and_nonfinite(self):
        for mean, variance in ((1, 0j), (1, 1j), (np.inf, -np.inf),
                               (np.nan, 0), (0, np.nan), (0, np.inf)):
            with self.subTest(mean=mean, variance=variance):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    with self.assertRaises(ValueError):
                        SISOFlatChannel(0, (mean, variance))

    def test_controls(self):
        for mean, variance in ((1, 0), (1j, 0), (0, 1), (0j, 1), (0.5, 0.75)):
            with self.subTest(mean=mean, variance=variance):
                channel = SISOFlatChannel(0, (mean, variance))
                self.assertEqual(channel.fading_param, (mean, variance))
        for mean, variance in ((1, 1), (0.5, 0.5), (0, 1.001), (1, 1e-9)):
            with self.subTest(mean=mean, variance=variance):
                with self.assertRaises(ValueError):
                    SISOFlatChannel(0, (mean, variance))
