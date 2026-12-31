import unittest
from pathlib import Path
from tools.reuse_audit import summary
class TestPairTiming(unittest.TestCase):
    def test_layers(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertAlmostEqual(d['shift']['saved']['median'],6.166)
        self.assertEqual(d['shift']['saved']['positive'],17)
        self.assertAlmostEqual(d['reuse']['saved']['median'],101.521)
        self.assertEqual(d['reuse']['saved']['positive'],29)
        self.assertAlmostEqual(d['reuse']['variant']['median'],247.7505)
