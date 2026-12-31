import unittest
from pathlib import Path
from tools.burst_audit import summary
class TestBursts(unittest.TestCase):
    def test_tables(self):
        data=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertEqual(data['positive_rings'],30)
        self.assertAlmostEqual(data['per_extra_ring_us'],3.36131,places=5)
        self.assertEqual(data['both']['positive'],30)
        self.assertAlmostEqual(data['both']['saved_percent'],38.4181,places=4)
        self.assertAlmostEqual(data['size_change_zb_both_t12']['median_us'],105.896)
