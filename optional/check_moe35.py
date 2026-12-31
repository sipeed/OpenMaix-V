"""Replay all selected expert projections of one synthetic input without batch shortcuts."""
import argparse
from pathlib import Path
import numpy as np
from .moe35 import Layer,Engine,route,cases
from .public_cases import bf16_bits
from .device_sim import evaluate


def verify(e):
    _,x=next(cases())
    ids,prob=route(x,e.w)
    e.prepare(ids)
    ref=e.run(x,'serial')[0]
    entry=e.q.graphs[2048]
    down=e.q.graphs[512]
    def product(name,inp,prog):
        c,s=e.q.packed(name)
        b=bf16_bits(inp)
        expected=e.q.matrix(b,c,s)
        buf=[]
        for r in range(0,len(c),128):
            parts=[]
            for j in range(0,b.shape[1],512):
                parts.extend([b[:,j:j+512].tobytes(),c[r:r+128,j//2:j//2+256].tobytes(),
                              bytes(512),s[r:r+128,j//16:j//16+32].reshape(128,16,2).transpose(1,0,2).tobytes()])
            buf.append(evaluate(prog,b''.join(parts)))
        if b''.join(buf)!=expected.tobytes():raise ValueError(name)
        return expected/e.q.factor
    all_y=[]
    for i in ids[0]:
        a=product((int(i),'gate_up'),x,entry)
        h=np.frombuffer(evaluate(e.activation,a.tobytes()+e.lut),'<f4')[None,:]
        all_y.append(product((int(i),'down'),h,down)[0])
    y=(np.stack(all_y)*prob[0,:,None]).sum(axis=0)
    if y.tobytes()!=ref.tobytes():raise ValueError('merge')
    print('expert IDs',ids[0].tolist(),'projection outputs',9*(1024+2048),'merged',y.size)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('layer',type=Path)
    p.add_argument('library',type=Path)
    a=p.parse_args()
    verify(Engine(Layer(a.layer),a.library,4))
