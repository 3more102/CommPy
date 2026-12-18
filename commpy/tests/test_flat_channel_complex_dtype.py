import unittest
import numpy as np

from commpy.channels import MIMOFlatChannel, SISOFlatChannel


class FlatChannelComplexDtype(unittest.TestCase):
    def test_complex64_input_is_rejected_by_real_channels(self):
        for channel in (SISOFlatChannel(noise_std=0),
                        MIMOFlatChannel(1, 1, noise_std=0)):
            with self.subTest(channel=type(channel).__name__), self.assertRaises(TypeError):
                channel.propagate(np.array([1 + 2j], dtype=np.complex64))

    def test_complex64_line_of_sight_selects_complex_channel(self):
        siso = SISOFlatChannel(noise_std=0, fading_param=(np.complex64(1j), 0))
        mimo = MIMOFlatChannel(1, 1, noise_std=0,
                               fading_param=(np.array([[1j]], dtype=np.complex64),
                                             np.zeros((1, 1)), np.eye(1)))
        for channel in (siso, mimo):
            with self.subTest(channel=type(channel).__name__):
                self.assertTrue(channel.isComplex)
                np.testing.assert_array_equal(channel.propagate(
                    np.array([2 + 1j], dtype=np.complex64)).ravel(), [-1 + 2j])

    def test_real_channel_still_accepts_real_samples(self):
        channel = SISOFlatChannel(noise_std=0)
        self.assertFalse(channel.isComplex)
        np.testing.assert_array_equal(channel.propagate(np.array([2., -1.])), [2., -1.])
