import unittest
from pathlib import Path
from tools.block_audit import summary
class TestBlockTiming(unittest.TestCase):
    def test_sizes(self):
        r=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertEqual(r['t12_to_152']['bytes'],104652800)
        self.assertAlmostEqual(r['t12_to_152']['delta_us']['median'],579.75)
        self.assertAlmostEqual(r['t12_to_152']['GB_per_s'],180.51367,places=5)
        self.assertEqual(r['res_saved_us']['positive'],28)
        self.assertAlmostEqual(r['rope_saved_us']['median'],12.5000625)
