"""Build a packed-argument device graph using the OpenMaix self-contained compiler."""
import argparse
from pathlib import Path
from tools.graphc import compile_source
from .link_rows import container
from .device_sim import plan

def build(text,definitions=(),*,fuse=False):
    lanes,data,n,m=compile_source(text,definitions,fuse=fuse)
    image=container([lanes],[1,n//4],[1,m//4],data)
    plan(image)
    return image

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('image',type=Path)
    p.add_argument('-D',action='append',default=[])
    p.add_argument('--cores',type=int,choices=[1,2,4],default=1,help='Independent X/Y slices per core')
    p.add_argument('--fuse',action='store_true',help='Fuse independent same-table activations')
    args=p.parse_args()
    with args.source.open() as f:
        text=f.read(16385)
    if args.cores==1:
        model=build(text,args.D,fuse=args.fuse)
    else:
        from .parallel_graph import build as replicate
        model=replicate(text,args.cores,args.D,fuse=args.fuse)
    with args.image.open('xb') as out:
        out.write(model)
