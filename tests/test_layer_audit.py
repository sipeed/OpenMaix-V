import unittest
from pathlib import Path
from tools.layer_audit import summary
class TestLayerTiming(unittest.TestCase):
    def test_layers(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertAlmostEqual(d['full']['median'],399.938)
        self.assertAlmostEqual(d['full_minus_c0']['median'],60.9165)
        self.assertAlmostEqual(d['c0_minus_c1']['median'],89.854)
        self.assertAlmostEqual(d['request_GB_per_s'],229.243079,places=5)
