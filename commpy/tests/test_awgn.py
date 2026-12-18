"""Check AWGN noise components without depending on random samples."""
import unittest
from unittest.mock import patch

import numpy as np

from commpy.channels import awgn


class TestAwgn(unittest.TestCase):
    def test_complex_dtype_gets_independent_quadrature_noise(self):
        for dtype in (np.complex64, np.complex128):
            with self.subTest(dtype=dtype), patch(
                "commpy.channels.randn", side_effect=[np.ones(2), -np.ones(2)]
            ) as draw:
                signal = np.ones(2, dtype=dtype)
                actual_noise = awgn(signal, 0) - signal
                np.testing.assert_allclose(actual_noise, (1 - 1j) / np.sqrt(2))
                self.assertEqual(draw.call_count, 2)

    def test_real_dtype_preserves_real_noise(self):
        with patch("commpy.channels.randn", return_value=np.ones(2)) as draw:
            signal = np.ones(2, dtype=np.float32)
            actual_noise = awgn(signal, 0) - signal
            np.testing.assert_allclose(actual_noise, 1)
            self.assertFalse(np.iscomplexobj(actual_noise))
            draw.assert_called_once_with(2)
