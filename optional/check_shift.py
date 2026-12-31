"""Test a run-time skip around 32 matrix products on rows of the benchmark."""
from pathlib import Path
import argparse
import numpy as np
from tools.conditional import shift
from .device_sim import plan,evaluate
from .link_rows import container
from .collective import CASES
from .public_cases import bf16_bits

def build(cores):
    code=[]
    storage=[]
    for core in range(cores):
        lanes,section,n,m=shift(core,cores)
        code.append(lanes)
        storage.append(section)
    return container(code,[1,(32+(cores+1)*1024+133120)//4],[1,cores*256],per_core=storage)

def check(name,folder=None):
    case=CASES[name]
    cores=case.cores[0]
    blob=build(cores)
    prog=plan(blob)
    for i,f in enumerate(case.feeds(cores,4)):
        w=bf16_bits(f['W'].T).reshape(2,128,256)
        fixed=np.ones(256,'<f4').tobytes()
        for tile in w:
            fixed+=tile.tobytes()+bytes(512)+np.ones(128,'<f4').tobytes()
        x=f['X'].reshape(cores,-1,256)
        result=np.empty_like(x)
        for j in range(x.shape[1]):
            packet=f['flag'].tobytes()+bytes(28)+x[:,j].tobytes()+fixed
            y=evaluate(prog,packet)
            result[:,j]=np.frombuffer(y,'<f4').reshape(cores,256)
            if folder and j==0 and i<2:
                d=folder/f'{name}{i}'
                d.mkdir()
                for key,v in [('model.axmodel',blob),('X.bin',packet),('want_Y.bin',y)]:
                    (d/key).write_bytes(v)
        np.testing.assert_array_equal(result.reshape(-1,256),case.answer(f,cores)['Y'])
        print(name,i,len(blob),x.shape,'match',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['branch_skip','wait'])
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.out:args.out.mkdir()
    check(args.name,args.out)
