import unittest
import numpy as np
from commpy.links import idd_decoder


def identity(x):
    return x


class IddDecoderContract(unittest.TestCase):
    def run_decode(self, run, prior):
        return run(np.zeros((2, 1)), np.ones((2, 1, 1)), [0, 1], 1., prior, 2)

    def test_invalid_iteration_counts(self):
        for count in (0, -2, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                idd_decoder(identity, identity, identity, count)

    def test_reject_broadcasting_and_wrong_prior_length(self):
        good_detector = lambda *args: np.array([2., -3.])
        for prior, decoder, detector in (
            (np.zeros(4), identity, lambda *args: 2.),
            (np.zeros(4), lambda x: np.array([1.]), good_detector),
            (np.zeros(5), identity, good_detector),
        ):
            with self.subTest(prior=prior, decoder=decoder, detector=detector):
                with self.assertRaises(ValueError):
                    self.run_decode(idd_decoder(detector, decoder, identity, 1), prior)

    def test_valid_llrs_match_detector_and_prior_is_unchanged(self):
        prior = np.array([.5, 2., -1., 3.])
        detector = lambda y, h, c, n, extrinsic: np.array([2., -3.]) + extrinsic
        decoder = lambda x: x + .25
        result = self.run_decode(idd_decoder(detector, decoder, identity, np.int64(2)), prior)
        np.testing.assert_array_equal(result, [2.25, -2.75, 2.25, -2.75])
        np.testing.assert_array_equal(prior, [.5, 2., -1., 3.])
