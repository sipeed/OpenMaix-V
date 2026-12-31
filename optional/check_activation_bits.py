"""Validate the N512 board data and optionally export larger independent cases."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from .activation_op import case,build
from .device_sim import plan,evaluate
from .nonlinear import table

EXPECTED={'silu': 'ad7b89073d02216a85e5d4fa8e4e32accaae6bd1331b2e36a3f970f17661ade7', 'sigmoid': 'dc8d9d772a5878cd094ed6c9cd2786f966d03fc29d3c7e37d70c9051ac55eaa1'}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    folder=parser.parse_args().out
    if folder:folder.mkdir()
    for kind,sha in EXPECTED.items():
        _,_,y,_=case(kind,512)
        if hashlib.sha256(y).hexdigest()!=sha:raise ValueError(kind)
        print(kind,'N512',len(y),'bytes match')
        if folder:
            image=build(kind,4096)
            rng=np.random.default_rng(617)
            x=rng.uniform(-9.99,9.99,4096).astype('<f4')
            v=rng.uniform(-2.,2.,4096).astype('<f4')
            data=x.tobytes()+v.tobytes()+table(kind)+bytes(16)
            y=evaluate(plan(image),data)
            d=folder/kind
            d.mkdir()
            for key,value in [('model.axmodel',image),('X.bin',data),('want_Y.bin',y)]:
                (d/key).write_bytes(value)
