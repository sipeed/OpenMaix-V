"""Compile residual and vector examples, checking every output byte."""
import argparse
from pathlib import Path
import numpy as np
from .device_sim import plan,evaluate
from .graph import build
from .project_test import packed

def check_graph(name,n):
    text=(Path(__file__).resolve().parents[1]/'examples'/'flow'/(name+'.omk')).read_text()
    rng=np.random.default_rng(n)
    if name=='residual':
        a=rng.integers(1,4,64,dtype='i4')
        w=rng.integers(-2,3,(128,64),dtype='i4')
        b=rng.integers(0,8,128,dtype='i4')
        x=packed(a,w)+b.astype('<f4').tobytes()
        y=a@w.T+b
        ref=np.r_[y,y@y,[0]*7].astype('<f4').tobytes()
        image=build(text)
    else:
        a=rng.integers(1,9,n).astype('f')
        b=rng.integers(1,9,n).astype('f')
        c=100-a*b
        x=np.concatenate([a,b,c]).tobytes()
        ref=np.full(n,100,'<f4').tobytes()+np.full(n,.1,'<f4').tobytes()
        image=build(text,[f'N={n}'])
    got=evaluate(plan(image),x)
    if got!=ref:
        raise ValueError(name)
    return {'model.axmodel':image,'X.bin':x,'want_Y.bin':ref}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.out:args.out.mkdir()
    for name in ('residual','vector'):
        for n in (128,256,512,1024,2048,4096):
            files=check_graph(name,n)
            print(name,"seed" if name=="residual" else "elements",n,'match',len(files['want_Y.bin']))
            if n==128 and args.out:
                dest=args.out/name
                dest.mkdir()
                for label,data in files.items():
                    (dest/label).write_bytes(data)
