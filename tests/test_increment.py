import unittest
from tools import control_audit,unit_audit,engine_audit

class IncrementTests(unittest.TestCase):
    def test_units(self):
        d=unit_audit.units()
        self.assertEqual(len(d),46)
        self.assertNotIn('adjusted_median_us',d['recip_128'])
        self.assertLess(d['add8_128']['adjusted_median_us'],0)
        self.assertEqual(d['sum_4096']['positive'],30)
    def test_control(self):
        d=control_audit.records()
        self.assertEqual(len(d),17)
        self.assertEqual(d['taken_512']['control'],'nop')
        self.assertAlmostEqual(d['taken_512']['increment_ns'],434.5,places=1)
        self.assertLess(d['local_512']['increment_ns'],0)
    def test_multi(self):
        n="both sdma2_only_28mb conv2_only_28mb conv2_sdma2_gateup qkv_loop conv4_only_9mb conv4_sdma2_qkv".split()
        d=engine_audit.audit(unit_audit.ROOT/'multi.txt',n,30,pairs=[(n[0],n[3])])
        self.assertAlmostEqual(d[n[0]+' minus '+n[3]]['median_percent'],6.5093,places=4)
