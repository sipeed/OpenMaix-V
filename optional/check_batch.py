"""Recreate three published g128 CRCs by batching decoded stream operations."""
from .stream_cpu import Stream,Batch,model
from .public_cases import xorshift64star,initial,uniform,bf16_bits,crc
import numpy as np

def run(backend):
    rng=xorshift64star()
    def project(a,n):
        k=a.shape[1]
        w=np.fromiter((next(rng)&255 for _ in range(n*k//2)),dtype='u1').reshape(n,k//2)
        q=(uniform(rng,n*k//128,32,320).reshape(n,-1)/16384).astype('<f4')
        runner=Stream(model('g128',k//512,True),backend)
        return runner.matrix(a,w,q)
    x=bf16_bits(initial(rng,'g128',64,2048))
    gate=project(x,4096)
    up=project(x,4096)
    down=project(gate,2048)
    for a,target in zip((gate,up,down),(0xdfd20169,0xcad0b658,0x1ef0cbc5)):
        got=crc(a.tobytes())
        print(a.shape,hex(got),got==target,flush=True)
        if got!=target:raise ValueError('published CRC mismatch')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('library')
    p.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    run(Batch(args.library,args.threads))
