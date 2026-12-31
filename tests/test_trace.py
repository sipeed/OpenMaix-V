import unittest
import random
from trace_summary import summary,duration
from guide import ROOT,load


class Trace(unittest.TestCase):
    def test_example(self):
        result=summary(load(ROOT/"examples/trace.json"),"synthetic")
        self.assertEqual([result[k] for k in ("complete","ignored","window","task_sum","covered","only_swap")],
                         [5,1,15,17,14,3])

    def test_union(self):
        rng=random.Random(2026)
        for _ in range(100):
            spans=[(i,i+rng.randint(1,5)) for i in rng.choices(range(20),k=12)]
            self.assertEqual(duration(spans),len({k for a,b in spans for k in range(a,b)}))

    def test_bad(self):
        for d in (0,-1,None,True,1e200):
            with self.assertRaises(ValueError):
                summary([dict(ph="X",ts=0,dur=d)],"synthetic")

    def test_unknown(self):
        out=summary([dict(ph="X",ts=0,dur=1,name="omitted",args=dict(cname="omitted"))],"compiler_estimate")
        self.assertNotIn("omitted",str(out))
        self.assertEqual(out["classes"],{"unclassified":1})
