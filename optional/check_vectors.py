"""Cross-check benchmark vector output CRCs with our tile compiler and simulator.
Independently implemented benchmark vector CRC checks.
"""
import numpy as np
from .check_lowbit import build,decode
from .device_sim import plan,evaluate
from tools.idma import crc

def xorshift64star():
    state=1
    while True:
        for shift in (-12,25,-27):
            state ^= state>>(-shift) if shift<0 else (state<<shift)%(1<<64)
        yield state*2685821657736338717%(1<<64)>>32

def uniform(rng,n,lo,hi):
    return np.fromiter((lo+(next(rng)*(hi-lo)//(1<<32)) for _ in range(n)),dtype='i4',count=n)

def bf(x):
    v=x.astype('<f4').view('<u4')
    return ((v+32767+((v>>16)&1))>>16).astype('<u2')

def vector(mode,b,k,n):
    rng=xorshift64star()
    x=(uniform(rng,b*k,-20,21).astype('i1') if mode=='s8' else bf(uniform(rng,b*k,-256,257)/128)).reshape(b,k)
    w=np.fromiter((next(rng)%256 for _ in range(n*k//2)),dtype='u1')
    w=w.reshape(n,k//2)
    stride=(k+511)//512*512
    lut=None
    if mode=='s8':
        q=np.full((n,1),.02,'<f4')
    elif mode=='g128':
        q=(uniform(rng,n*stride//128,32,320).astype('<f4')/16384).reshape(n,stride//128)[:,:k//128]
        lut=bytes(next(i for i in range(256) if decode(i)==(v if v<8 else v-16)) for v in range(16))
    else:
        q=uniform(rng,n*stride//16,24,64).astype('u1').reshape(n,stride//16)[:,:k//16]
    compiled=plan(build(mode,k,lut))
    y=np.empty((b,n),dtype='i1' if mode=='s8' else '<u2')
    for start in range(0,n,128):
        span=slice(start,start+128)
        factors=q[span].T
        if mode=='fp4':
            factors=factors.reshape(-1,2,128).transpose(0,2,1)
        packed=w[span].tobytes()+bytes(512)+factors.tobytes()
        for j in range(b):
            raw=evaluate(compiled,x[j].tobytes()+packed)
            y[j,span]=np.frombuffer(raw,'i1') if mode=='s8' else bf(np.frombuffer(raw,'<f4'))
    return crc(y.tobytes())

if __name__=='__main__':
    for mode,b,k,n,want in [('s8',1,1024,1024,0xa0e293f5),('g128',12,128,256,0x64352c7f),
                             ('g128',12,1024,256,0x999f7317),('fp4',12,640,256,0x1b0a3fc3)]:
        got=vector(mode,b,k,n)
        print(mode,b,k,n,hex(got),hex(want),got==want)
        if got!=want:raise ValueError('tile output mismatch')
