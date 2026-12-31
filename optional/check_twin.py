"""All eight query heads in one call. Two heads per core share keys and values."""
import argparse
from pathlib import Path
import numpy as np
from .parallel_graph import build
from .device_sim import plan,evaluate
from .check_attention import source,case

def image():
    return build((Path(__file__).resolve().parents[1]/'examples/flow/twin.omk').read_text(),4)

def check():
    single=plan(build(source(),1))
    blob=image()
    prog=plan(blob)
    rng=np.random.default_rng(185)
    for n in range(1,9):
        data=want=b''
        for i in range(4):
            k,v=rng.normal(size=(2,n,8)).astype('<f4')
            q,r=rng.normal(size=(2,8)).astype('<f4')
            x,y,_=case(single,q,k,v)
            x2,y2,_=case(single,r,k,v)
            if x[32:]!=x2[32:]:raise ValueError('shared input')
            data+=x[:32]+x2[:32]+x[32:]
            want+=y+y2
        if evaluate(prog,data)!=want:raise ValueError('query mismatch')
    return blob,data,want

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path)
    a.add_argument('--story',type=Path)
    args=a.parse_args()
    blob,x,y=check()
    print(len(blob),len(x),len(y))
    if args.out:
        args.out.mkdir()
        for key,v in [('model.axmodel',blob),('X.bin',x),('want_Y.bin',y)]:
            (args.out/key).write_bytes(v)
    if args.story:
        with (args.story/'attend8.axmodel').open('xb') as f:f.write(blob)
