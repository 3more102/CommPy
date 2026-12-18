import unittest
import numpy as np

from commpy.wifi80211 import Wifi80211


class WifiMcsSelection(unittest.TestCase):
    def test_out_of_range_or_noninteger_mcs_is_not_a_simulation_mode(self):
        for invalid in (-1, -10, 10, 100, 1.5, "2", True):
            with self.subTest(mcs=invalid), self.assertRaisesRegex(ValueError, "MCS"):
                Wifi80211(invalid)

    def test_all_documented_modes_keep_their_mapping(self):
        bits = [1, 2, 2, 4, 4, 6, 6, 6, 8, 8]
        rates = [(1, 2), (1, 2), (3, 4), (1, 2), (3, 4),
                 (2, 3), (3, 4), (5, 6), (3, 4), (5, 6)]
        for mcs, (bit_count, rate) in enumerate(zip(bits, rates)):
            with self.subTest(mcs=mcs):
                wifi = Wifi80211(np.int64(mcs))
                self.assertEqual(wifi.get_modem().num_bits_symbol, bit_count)
                self.assertEqual(wifi._get_coding(), rate)
