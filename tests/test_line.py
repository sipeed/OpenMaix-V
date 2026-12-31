import itertools
import json
import math
import struct
import unittest
from tools.linec import compile_kernel, dump
from tools.linesim import simulate, load

BASE = dict(sdma=0,start=1,power_step=1,read=0,nop=False)


class Line(unittest.TestCase):
    def test_matrix(self):
        for u,x,s,r,nop in itertools.product((0,1),(1,1.5),(-2,0,1),range(8),(False,True)):
            plan = dict(sdma=u,start=x,power_step=s,read=r,nop=nop)
            got = simulate(load(dump(compile_kernel(plan))))
            self.assertEqual(got['sdma'], u)
            want = [math.ldexp(x,s*i) for i in (*range(7),r)]
            self.assertEqual(got['bytes'], struct.pack('<8f',*want).hex())

    def test_image_edits(self):
        p = compile_kernel(BASE)
        for i in (0,1):
            for j in (0,3,-1):
                bad = list(map(list,p))
                bad[i][j] = (1<<64)-1
                with self.assertRaises(ValueError):
                    simulate(bad)
        altered = [list(l) for l in p]
        i = next(i for i,w in enumerate(p[0]) if w&255==0xaa)
        altered[0][i] = (512<<8)|0xaa
        with self.assertRaisesRegex(ValueError,'target'):
            simulate(altered)

    def test_limits(self):
        for k,v in [('sdma',2),('start',float('inf')),('start',0),('nop',42),('read',8),
                    ('power_step',9),('read',-1),('file','any')]:
            with self.assertRaises(ValueError):
                compile_kernel(dict(BASE,**{k:v}))
        for invalid in ('{}','null','[]',dump(compile_kernel(BASE)).replace('line.1','line.2')):
            with self.assertRaises(ValueError):
                load(invalid)

    def test_default(self):
        text=dump(compile_kernel(BASE))
        self.assertEqual(simulate(load(text))['Y'], (1,2,4,8,16,32,64,1))
        self.assertNotIn('start',json.loads(text))
