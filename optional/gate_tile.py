"""Reproduce the activation part of the published gate case via emitted TENG instructions."""
from .graph import build
from .device_sim import plan,evaluate
from .public_cases import xorshift64star,initial,product,crc
from .nonlinear import table
import numpy as np

def run():
    rng=xorshift64star()
    x=initial(rng,'fp4',12,2048)
    z=product(rng,'fp4',x,1024,None)
    left,right=np.hsplit(z,2)
    image=build("""input G bf16 512
input U bf16 512
input T u8 1728
silu.bf16 H G T
mul.bf16 Y H U
return Y""")
    model=plan(image)
    payload=table('silu')+bytes(16)
    rows=[a.tobytes()+b.tobytes()+payload for a,b in zip(left,right)]
    outputs=[evaluate(model,v) for v in rows]
    value=crc(b''.join(outputs))
    print('host product, compiled activation and multiply',len(rows),hex(value))
    if value!=0xb6948cb5:raise ValueError('published gate checksum')
    return image,rows,outputs

if __name__=='__main__':
    from pathlib import Path
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    dest=parser.parse_args().out
    image,x,y=run()
    if dest:
        dest.mkdir()
        for key,v in [('model.axmodel',image),('X.bin',x[0]),('want_Y.bin',y[0])]:
            (dest/key).write_bytes(v)
