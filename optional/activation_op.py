"""Compile a TENG lookup and a following vector multiply on the same dispatcher."""
from .nonlinear import table,activation
from .graph import build as compile_graph
from .device_sim import plan,evaluate
from pathlib import Path
import numpy as np

def build(kind,n):
    if kind not in ('silu','sigmoid'):raise ValueError('unknown function')
    return compile_graph(f"""input X f32 $N
input V f32 $N
input T u8 1728
{kind} H X T
mul Y H V
return H Y""",[f'N={n}'])

def case(kind,n):
    image=build(kind,n)
    a=np.linspace(-12,12,n,dtype='<f4')
    b=np.linspace(.25,1,n,dtype='<f4')
    raw=table(kind)
    data=a.tobytes()+b.tobytes()+raw+bytes(16)
    got=evaluate(plan(image),data)
    h,y=np.frombuffer(got,'<f4').reshape(2,n)
    ref=activation(a.astype('d'),kind)
    error=float(np.max(abs(h-ref)))
    if error>.0005 or not np.array_equal(h*b,y):
        raise ValueError('activation mismatch')
    return image,data,got,error

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    root=p.parse_args().out
    if root:root.mkdir()
    for name in ('silu','sigmoid'):
        for n in (128,512,4096):
            image,data,y,err=case(name,n)
            print(name,n,err,len(y))
            if root and n==512:
                d=root/name
                d.mkdir()
                for key,value in [('model.axmodel',image),('X.bin',data),('want_Y.bin',y)]:
                    (d/key).write_bytes(value)
