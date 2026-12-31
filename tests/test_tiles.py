import random
import unittest
from tools.tiles import simulate,compile_tiles,pack4,unpack4,bf16

SRC="projection rows=2 channels=3 slots=2 cores=2 weights=s4 ocm=512"


class TileTest(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(pack4([-8,7,-1]),b"\x78\x0f")
        self.assertEqual(unpack4(pack4(list(range(-8,8))),16),list(range(-8,8)))
        self.assertRaises(ValueError,pack4,[8])
        self.assertRaises(ValueError,unpack4,b"\xff",1)
        self.assertEqual(bf16(1+2**-8),1)
        self.assertEqual(bf16(1+3*2**-8),1+2**-6)

    def test_projection(self):
        rng=random.Random(314159)
        for m,n,k in [(1,1,1),(3,7,5),(11,5,14)]:
            def row():
                return [rng.randrange(-8,8) for _ in range(k)]
            x=[row() for i in range(m)]
            weight=[row() for j in range(n)]
            bias=list(range(n))
            expected=[[sum(a*b for a,b in zip(r,w))+j for j,w in enumerate(weight)] for r in x]
            for cores in [1,2,4]:
                for fmt in ["bf16","s4"]:
                    for slots in [1,2]:
                        src=SRC.replace("s4",fmt).replace("cores=2",f"cores={cores}").replace("slots=2",f"slots={slots}")
                        result=simulate(src,dict(x=x,weight=weight,bias=bias))
                        self.assertEqual(result["output"],expected)
                        end={}
                        for event in result["events"]:
                            for key in [event["slot"],(event["core"],event["unit"])]:
                                self.assertGreaterEqual(event["ts"],end.get(key,0))
                                end[key]=event["ts"]+event["dur"]
                        self.assertEqual(result["cycles"],max(end.values()))

    def test_bad_plan(self):
        fixture=dict(x=[[1]],weight=[[2]],bias=[3])
        for src in [SRC+" slots=1",SRC.replace("512","1"),SRC.replace("cores=2","cores=3"),
                    "projection",SRC+" target=unknown"]:
            self.assertRaises(ValueError,compile_tiles,src,fixture)
        self.assertRaises(ValueError,simulate,SRC,dict(fixture,weight=[[7,8]]))
