import unittest
from pathlib import Path
from tools.split_audit import summary
class TestSplitTiming(unittest.TestCase):
    def test_splits(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertEqual(d['down2_saving']['positive'],24)
        self.assertEqual(d['o2_saving']['positive'],23)
        self.assertAlmostEqual(d['down2_saving']['median'],18.208)
        self.assertAlmostEqual(d['o2_saving']['median'],16.6245)
        self.assertAlmostEqual(d['read8']['average']['median'],210.3335)
