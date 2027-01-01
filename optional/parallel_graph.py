"""Replicate a closed one-core graph over disjoint packed X and Y regions."""
from .device_sim import plan,parse
from .link_rows import container
from tools.graphc import compile_source

def build(text,count,definitions=(),*,fuse=False):
    if count not in (1,2,4):raise ValueError('core count')
    programs=[]
    storage=[]
    for i in range(count):
        lanes,data,n,m=compile_source(text,definitions,replica=i,fuse=fuse)
        programs.append(lanes)
        storage.append(data)
    if n*count>1048576 or m*count>65536:raise ValueError('envelope')
    image=container(programs,[1,count*n//4],[1,count*m//4],per_core=storage)
    plan(image)
    return image

if __name__=='__main__':
    from pathlib import Path
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('image',type=Path)
    p.add_argument('--cores',type=int,required=True)
    p.add_argument('-D',action='append',default=[])
    p.add_argument('--fuse',action='store_true',help='Fuse independent same-table activations')
    args=p.parse_args()
    with args.source.open() as f:
        image=build(f.read(16385),args.cores,args.D,fuse=args.fuse)
    with args.image.open('xb') as f:f.write(image)
