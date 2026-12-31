import unittest
from bench import cases, measure, error


class HostBench(unittest.TestCase):
    def test_known_answers(self):
        for t in (1,16,32):
            for d,y in cases(t):
                row = measure(d,y,0,1)
                self.assertEqual(row["success"],1)
                self.assertEqual(row["max_finite_error"],0.)

    def test_exclude_failed(self):
        calls = iter([[[0]], [[2]], [[float("nan")]], [[2]], [[1]]])
        ticks = iter([0,1,1,3,3,6,6,10,10,15])
        r = measure({"op":"test"},[[2]],1,4,lambda d: next(calls),lambda: next(ticks))
        self.assertEqual(r["samples_ns"],[None,2,None,4,None])
        self.assertEqual((r["warmup_errors"],r["success"],r["errors"]),(1,2,2))
        self.assertEqual((r["median_ns"],r["p95_ns"]),(3,4))
        self.assertEqual([f["index"] for f in r["failures"]],[0,2,4])

    def test_no_valid(self):
        r = measure({"op":"test"},[[1]],0,2,lambda d:[[0]])
        self.assertIsNone(r["p95_ns"])
        self.assertIsNone(r["median_ns"])
        self.assertEqual(r["max_finite_error"],1)
        with self.assertRaises(ValueError):
            error([[1]],[[1,2]])
        with self.assertRaises(ValueError):
            measure({},[],0,501)
