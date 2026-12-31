import unittest
import subprocess
import json
import sys
from guide import load, ROOT
from lab import timing,quantize
from schedule import schedule


def data(name):
    return load(ROOT/"examples"/(name+".json"))


class Lab(unittest.TestCase):
    def test_hazard(self):
        r=schedule(data("overwrite_hazard"))
        self.assertEqual(r["elapsed"],18)
        self.assertEqual(r["hazards"],[dict(buffer="A",tasks=["compute0","read2"],start=6,end=8)])
        self.assertFalse(schedule(data("two_slots"))["hazards"])

    def test_bad_task(self):
        for d in [[None],[dict(id="a",lane="b",duration=1,after=[[]])]]:
            with self.assertRaises(ValueError):
                schedule(d)

    def test_round(self):
        rows=quantize(data("weights"))["rows"]
        self.assertEqual(rows[0]["codes"],[-7,-2,0,7])
        self.assertEqual(rows[1]["max_abs_error"],0)
        self.assertEqual(rows[2]["codes"],[0,0,0,7])

    def test_failed(self):
        r=timing(dict(data("timing"),samples_ms=[None]*4))
        self.assertEqual(r["warmup_errors"],2)
        self.assertIsNone(r["median_ms"])
        self.assertIsNone(r["p95_ms"])

    def test_timing(self):
        r=timing(data("timing"))
        self.assertEqual([r[k] for k in ("median_ms","p95_ms","errors","success")],[4,6,1,5])
        with self.assertRaises(ValueError):
            timing(dict(data("timing"),origin="board"))

    def test_command_errors(self):
        for args in (["guide.py","check","examples/wrong_layout.json"],
                     ["schedule.py","examples/linear.json"],["lab.py","timing","examples/attention.json"]):
            p=subprocess.run([sys.executable,"-B",*args],cwd=ROOT,capture_output=True)
            self.assertEqual(p.returncode,2)
            self.assertIn("error",json.loads(p.stderr))

    def test_queries(self):
        for term,key in [("RMSNorm","norm.rms"),("因果","attention.causal"),("buffer A","schedule.hazard")]:
            b=subprocess.check_output([sys.executable,"-B","guide.py","search",term],cwd=ROOT)
            self.assertIn(key,[c["id"]for c in json.loads(b)])
