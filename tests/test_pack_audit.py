import unittest
from pathlib import Path
from tools.pack_audit import summary
class TestPackTiming(unittest.TestCase):
    def test_layer_pairs(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertAlmostEqual(d['full_minus_s6f']['median'],32.397)
        self.assertAlmostEqual(d['full_minus_s6sk']['median'],54.3125)
        self.assertAlmostEqual(d['s6f_minus_s6sk']['median'],22.7085)
        self.assertEqual(d['s6f_minus_s6sk']['positive'],28)
