import unittest
import hashlib
import math
import re
from guide import ROOT, lookup, load, verify, reference
from schedule import schedule


def fixture(name):
    return load(ROOT/"examples"/(name+".json"))


class Test(unittest.TestCase):
    def test_examples(self):
        for name in ["linear","rmsnorm","attention"]:
            self.assertLessEqual(verify(fixture(name))["max_abs_error"],1e-6)

    def test_layout(self):
        with self.assertRaisesRegex(ValueError,"weight"):
            verify(fixture("wrong_layout"))

    def test_shape(self):
        for x in ([[1],[2,3]],[[float("nan")]],[[True]],[],[[]]):
            with self.assertRaises(ValueError):
                reference(dict(fixture("linear"),x=x))

    def test_expected(self):
        d=fixture("linear")
        d["expected"][0][0]=1
        with self.assertRaisesRegex(ValueError,"mismatch"):
            verify(d)

    def test_rms(self):
        for eps in (0,-1,float("inf"),True):
            with self.assertRaisesRegex(ValueError,"epsilon"):
                reference(dict(fixture("rmsnorm"),epsilon=eps))

    def test_causal(self):
        d=fixture("attention")
        d["v"][1]=[999,999]
        self.assertEqual(reference(d)[0],[2,4])

    def test_softmax(self):
        d=dict(fixture("attention"),q=[[1],[1]],k=[[0],[1]],v=[[0],[1]])
        self.assertAlmostEqual(reference(d)[1][0],math.e/(1+math.e))
        d["k"]=[[10000],[10001]]
        self.assertAlmostEqual(reference(d)[1][0],math.e/(1+math.e))

    def test_no_forward_dependencies(self):
        for k in ("compute2","absent"):
            d=fixture("two_slots")
            d[0]["after"]=[k]
            with self.assertRaises(ValueError):
                schedule(d)

    def test_dependency(self):
        d=fixture("two_slots")
        r=schedule(d)
        self.assertEqual((r["serial"],r["elapsed"],r["trace"][4]["start"]),(24,18,8))
        d[2]["after"]=["compute0"]
        d[4]["after"]=["compute1"]
        self.assertEqual(schedule(d)["elapsed"],24)

    def test_evidence(self):
        cards=lookup("*")
        self.assertEqual(len(set(x["id"] for x in cards)),len(cards))
        for c in cards:
            self.assertTrue((ROOT/c["doc"]).is_file())
            self.assertEqual(c["url"], c["doc"])
            target = (ROOT/c["doc"]).resolve()
            self.assertTrue(target.is_relative_to(ROOT))
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), c["sha256"])
            self.assertIn(c["exit_code"], (0, 2))
            self.assertTrue(c["avoid"] and c["scope"] and c["claim"])
            self.assertEqual(lookup(c["id"]),[c])
        with self.assertRaises(ValueError):
            lookup("made.up")

    def test_links(self):
        for p in ROOT.rglob("*.md"):
            for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
                if not link.startswith("https://"):
                    self.assertTrue((p.parent/link.split("#")[0]).exists(),link)
