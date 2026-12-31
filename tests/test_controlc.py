import unittest
from tools.controlc import compile_source
from tools.loop_matrix import check
from tools.dispatch import simulate


class Compiler(unittest.TestCase):
    def execute(self,source):
        listing,code,regs=compile_source(source)
        result=simulate(code,limit=100000)
        return {name:result['registers'][index] for name,index in regs.items()}

    def test_pairs(self):
        for n in (0,100,200,400):
            for count in (0,1,4,16,64):
                a,b=check(n,count)
                self.assertEqual(a[3],n+7)
                self.assertEqual(a[-1]-b[-1],n*count)
                self.assertEqual(b[-1],4+count*4)

    def test_nested(self):
        for flag in (0,1):
            for i in range(6):
                for j in range(7):
                    source=f"""x=4294967295
flag={flag}
for _ in range({i}):
    for _ in range({j}):
        if flag:
            x+=3
        else:
            x+=7
y=x"""
                    target=(i*j*(3 if flag else 7)-1)%2**32
                    self.assertEqual(self.execute(source),dict(x=target,y=target,flag=flag))

    def test_assignment(self):
        self.assertEqual(self.execute('f=0\nif f:\n x=1\nelse:\n x=3\ny=x'),dict(x=3,y=3,f=0))
        for bad in ['f=0\nif f:\n x=3\ny=x','for _ in range(0):\n x=1\ny=x','x=x','x+=1']:
            with self.assertRaises(ValueError):
                compile_source(bad)

    def test_bounds(self):
        for bad in ['nop(401)','import sys','x=True','f(1)','x=4294967296',
                    'for _ in range(4096):\n nop(400)','nop(400)\n'*11,'if missing:\n x=0',
                    'while True:\n nop(2)','x=3\nx-=1','nop=1','nop(-1)']:
            with self.assertRaises(ValueError):
                compile_source(bad)
