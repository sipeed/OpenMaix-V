import unittest
from pathlib import Path
from tools.group_audit import summary
class TestGroups(unittest.TestCase):
    def test_groups(self):
        r=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertEqual(r['tiled_saving_us']['positive'],30)
        self.assertAlmostEqual(r['tiled_saving_us']['median'],47.533875)
        self.assertAlmostEqual(r['serial_saving_us']['median'],48.2135)
        self.assertAlmostEqual(r['layer_zb1_minus_layer_zb2']['median'],40.1255)
