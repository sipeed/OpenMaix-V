"""Shard one streamed projection over disjoint groups of 128 output channels."""
from tools.two_pass import compile_segments
from .link_rows import container
from .device_sim import plan,evaluate

def build(kind,passes,cores,narrow=False):
    if cores not in (1,2,4):raise ValueError('core count')
    programs=[]
    sections=[]
    for i in range(cores):
        lanes,data,n,m=compile_segments(kind,passes,narrow,stream=True,replica=i)
        programs.append(lanes)
        sections.append(data)
    if cores*n>1048576 and not (kind in ('g128','fp4') and not narrow and cores*n<=6*1024*1024):raise ValueError('shared packet too large')
    return container(programs,[1,cores*n//4],[1,cores*m//4],per_core=sections)

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=['fp4','g128'])
    p.add_argument('width',type=int,help='K, 1024..12288 in multiples of 512')
    p.add_argument('image',type=Path)
    p.add_argument('--cores',type=int,choices=[1,2,4],default=1)
    p.add_argument('--bf16',action='store_true',help='Write BF16 instead of FP32')
    args=p.parse_args()
    if args.width%512:p.error('width must be a multiple of 512')
    blob=build(args.kind,args.width//512,args.cores,args.bf16)
    plan(blob)
    with args.image.open('xb') as f:f.write(blob)
