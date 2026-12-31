import unittest
from pathlib import Path
from tools.ablation_audit import summary
class TestAblationTiming(unittest.TestCase):
    def test_layer_pairs(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        for k,value,count in [('b_zc',-12.73,15),('c_teng4',-7.8955,18),('d_io',-9.3955,18)]:
            self.assertAlmostEqual(d['saved'][k]['median'],value)
            self.assertEqual(d['saved'][k]['positive'],count)
            self.assertLess(max(d['halves'][k]),0)
