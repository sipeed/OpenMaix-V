"""Execute complete K1024..4096 segmented projections in one graph."""
from tools.two_pass import compile_segments
from .low_precision import case
from .link_rows import container
from .device_sim import plan,evaluate
from .public_cases import bf16_bits
from .scalar_g128 import reference
from .fused_cases import host_float
import numpy as np
from pathlib import Path

def image(kind,count,bf16):
    lanes,data,n,m=compile_segments(kind,count,bf16)
    return container([lanes],[1,n//4],[1,m//4],data)

def outputs(kind,count,seed):
    data=bytearray()
    prev=0
    for j in range(count):
        _,x,y=case(kind,512,seed+j)
        data.extend(x)
        if j==count-1 and kind=='g128':
            a=host_float(np.frombuffer(x[:1024],'<u2'))
            w=np.frombuffer(x[1024:33792],'u1').reshape(128,-1)
            q=np.frombuffer(x[34304:],'<f4').reshape(4,128).T
            for g in range(4):
                values=reference(a[g*128:g*128+128],(w[:,64*g:64*g+64].copy(),q[:,g:g+1]))[0]
                prev=prev+values
        else:
            prev=prev+np.frombuffer(y,'<f4')
    return bytes(data),prev

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    root=p.parse_args().out
    if root:root.mkdir()
    for kind in ('g128','fp4'):
        for count in (2,3,4,5,8):
            x,z=outputs(kind,count,1243)
            for narrow in (False,True):
                model=image(kind,count,narrow)
                y=evaluate(plan(model),x)
                if y!=(bf16_bits(z) if narrow else z).tobytes():raise ValueError('different output')
                print(kind,512*count,len(model),len(x),len(y))
                if root and count==8:
                    d=root/(kind+('_bf' if narrow else '_fp'))
                    d.mkdir()
                    for key,v in [('model.axmodel',model),('X.bin',x),('want_Y.bin',y)]:
                        (d/key).write_bytes(v)
