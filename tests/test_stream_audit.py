import unittest
from pathlib import Path
from tools.stream_audit import summary
class TestStreamTiming(unittest.TestCase):
    def test_streams(self):
        d=summary(Path(__file__).resolve().parents[1]/'data/timing')
        self.assertAlmostEqual(d['stream2']['delta_us']['median'],233.667)
        self.assertEqual(d['stream4s']['bytes'],71761920)
        self.assertAlmostEqual(d['down_us']['median'],108.979)
        self.assertAlmostEqual(d['cache_us']['median'],6.234375)
