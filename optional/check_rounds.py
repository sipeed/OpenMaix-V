"""Fresh holdouts for FP32 multiply-add, sum, and sum of squares."""
from pathlib import Path
from .graph import build
from .device_sim import plan,evaluate
import numpy as np

def case(n,seed):
    m=build(f"""input A f32 {n}
input B f32 {n}
input C f32 {n}
fma R A B C
sum S R
squares Q R
return R S Q""")
    a,b,c=np.random.default_rng(seed).normal(size=(3,n)).astype('<f4')
    c[::2]=-(a*b)[::2]
    x=np.stack([a,b,c]).tobytes()
    y=evaluate(plan(m),x)
    data=np.frombuffer(y,'<f4')
    ref=a*b+c
    np.testing.assert_array_equal(data[:n],ref)
    np.testing.assert_allclose(data[n::8],[ref.sum(dtype='d'),(ref.astype('d')**2).sum()],atol=1.e-4,rtol=3.e-6)
    return m,x,y,int(np.count_nonzero((a.astype('d')*b+c).astype('<f4')!=ref))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    root=p.parse_args().out
    if root:root.mkdir()
    for n in (40,256,3072):
        model,x,y,diff=case(n,731+n)
        print(n,len(x),len(y),diff)
        if root:
            folder=root/str(n)
            folder.mkdir()
            for key,v in [('model.axmodel',model),('X.bin',x),('want_Y.bin',y)]:
                (folder/key).write_bytes(v)
