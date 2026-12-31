import unittest
from pathlib import Path
from tools.shifts_audit import summary
class TestShiftsTiming(unittest.TestCase):
    def test_layer_pairs(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertAlmostEqual(d['s6f_minus_s7f']['median'],-29.5415)
        self.assertAlmostEqual(d['s6f_minus_s8f']['median'],-17.9985)
        self.assertAlmostEqual(d['s7f_minus_s8f']['median'],5.8335)
        self.assertEqual(d['s7f_minus_s8f']['positive'],17)
