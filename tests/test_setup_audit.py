import unittest
from pathlib import Path
from tools.setup_audit import summary
class TestSetup(unittest.TestCase):
    def test_config(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertEqual(d['ldi_extra_ns']['positive'],12)
        self.assertEqual(d['mv_extra_ns']['positive'],10)
        self.assertAlmostEqual(d['mv_extra_ns']['median'],-0.65362549)
        self.assertAlmostEqual(d['nop_1_8192_delta_us']['median'],3.708)
