import unittest

from nsan.analysis import first_sustained_threshold, paired_estimate


class AnalysisTests(unittest.TestCase):
    def test_pairing_and_threshold(self):
        clear = paired_estimate([.031, .033, .032, .032], draws=1000)
        self.assertEqual(clear["n"], 4)
        self.assertAlmostEqual(clear["point"], .032)
        self.assertTrue(clear["supports_positive_practical"])
        self.assertTrue(clear["supports_at_least_minimum"])
        small = paired_estimate([.001, .002, .003], draws=1000)
        self.assertFalse(small["supports_positive_practical"])
        self.assertTrue(small["rules_out_minimum"])

    def test_tiny_and_invalid_samples(self):
        self.assertIsNone(paired_estimate([])["point"])
        self.assertIsNone(paired_estimate([.2])["interval"])
        with self.assertRaises(ValueError):
            paired_estimate([float("nan")])

    def test_training_time_keeps_nonattainers(self):
        self.assertEqual(first_sustained_threshold([(10,.76), (20,.73), (30,.75), (40,.78)]),30)
        self.assertIsNone(first_sustained_threshold([(10,.76), (20,.73), (30,.79)]))
