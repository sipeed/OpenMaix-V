import unittest
from optional.compare8 import ORDER,summarize

class Compare(unittest.TestCase):
    def setUp(self):
        self.log='setup_us 1000.0\n'+''.join(
            f'round {r} slot {j} schedule {k} calls {64*k} checked 655360 elapsed_us {k*1000}.0 sync_us {k*500}.0\n'
            for r,seq in enumerate(ORDER) for j,k in enumerate(seq))
    def test_balanced(self):
        d=summarize(self.log)
        self.assertEqual(len(set(ORDER)),6)
        self.assertEqual(d['calls'],35712)
        self.assertEqual(d['checked'],11796480)
        self.assertEqual(d['pairs']['29-27']['positive'],6)
        self.assertEqual(d['pairs']['37-27']['median_ms'],10)
    def test_bad(self):
        for a,b in [('slot 0','slot 2'),('655360','655359'),('sync_us 18500.0','sync_us 40000.0'),
                    ('schedule 29','schedule 27'),('2368','2367')]:
            self.assertIn(a,self.log)
            with self.assertRaises(ValueError):summarize(self.log.replace(a,b,1))
    def test_device(self):
        from pathlib import Path
        log=(Path(__file__).resolve().parents[1]/'data/qwen/compare8_device.txt').read_text()
        d=summarize(log)
        self.assertAlmostEqual(d['pairs']['37-27']['median_percent'],19.83884,places=4)
        self.assertEqual(d['pairs']['29-27']['positive'],6)
        self.assertEqual(d['pairs']['37-29']['positive'],6)
