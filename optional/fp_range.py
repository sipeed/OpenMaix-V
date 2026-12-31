"""Finite E2M1 dot products isolating cancellation, magnitude and exact zeros."""
from pathlib import Path
from .low_precision import case
from .device_sim import plan,evaluate
from .public_cases import bf16_bits
import numpy as np

def data():
    model,_,_=case('fp4',128,1)
    prog=plan(model)
    for name in ['shift','code','dense','pairs','cross']:
        x=np.zeros(128)
        codes=np.zeros((128,128),dtype='u1')
        scales=np.full((4,128,2),56,'u1')
        for i in range(128):
            j=i//16
            loc=16*j
            x[loc:loc+2]=1
            x[loc+2]=1.75*2.**(-13-j*2)
            codes[i,loc:loc+2]=[2,10]
            codes[i,loc+2]=i%16
            if name=='code':
                x[loc+2]=1.25*2.**-22
                codes[i,loc:loc+2]=[j,8+j]
            if name=='dense':
                x[loc+2:loc+16]=1.5*2.**(-12-j*2)
                codes[i,loc+2:loc+16]=i%16
            if name=='pairs':
                scales[j//2,i,j%2]=24+i%40
            if name=='cross':
                codes[i,loc+2]=0
                codes[i,loc+2+16 if j%2==0 else loc+2-16]=i%16
        raw=bf16_bits(x).tobytes()+(codes[:,::2]+16*codes[:,1::2]).tobytes()+bytes(512)+scales.tobytes()
        yield name,model,raw,evaluate(prog,raw)

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    root.mkdir()
    for name,image,x,y in data():
        d=root/name
        d.mkdir()
        for key,v in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
            (d/key).write_bytes(v)
