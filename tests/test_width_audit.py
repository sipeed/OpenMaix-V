import unittest
from pathlib import Path
from tools.width_audit import summary
class TestWidthTiming(unittest.TestCase):
    def test_widths(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertEqual(d['joint_saving']['positive'],16)
        self.assertAlmostEqual(d['joint_saving']['median'],5.8525)
        self.assertAlmostEqual(d['down']['saving']['median'],8.3945)
        self.assertAlmostEqual(d['o']['saving']['median'],6.6035)
