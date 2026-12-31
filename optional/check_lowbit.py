"""One-token packed projection tests. Compare device instructions with unpacked CPU products."""
from tools import lowbit
from tools.idma import program
# Separate scalar reference. Encode each magnitude via the FP8 grid.
def decode(index):
    index=int(index)
    high=(index%128)//8
    signed=-1 if index>=128 else 1
    if index%128==127:
        return float('nan')
    if high==0:
        return signed*(index%8)/512
    return signed*2.0**(high-7)*(1+(index%8)/8)

LEVELS=[0.,.5,1.,1.5,2.,3.,4.,6.]
E2M1=bytes(next(i for i in range(127) if decode(i)==v)+s for s in [0,128] for v in LEVELS)
from .link_rows import container
from .device_sim import plan,evaluate
import numpy as np
from pathlib import Path

def build(mode,k,lut):
    act,w,q,size=lowbit.sizes(mode,k)
    lanes,sections=program(lowbit.lower(mode,k,lut))
    return container([lanes],[1,(act+w+q)//4],[1,size//4],sections)

def widths(mode):
    return (64,128,192) if mode=='fp8' else (128,256,512,1024,1536)


def fp8_case(k):
    rng=np.random.default_rng(300+k)
    x=rng.integers(-8,9,k,dtype='i2')
    w=rng.integers(-4,5,(128,k),dtype='i2')
    codes=np.array([0,56,64,68,72],dtype='u1')[abs(w)]
    codes[w<0] |= 128
    scale=(np.arange(128,dtype='<f4')+128)/256
    act=(x.astype('<f4').view('<u4')>>16).astype('<u2')
    data=act.tobytes()+codes.tobytes()+bytes(512)+scale.tobytes()
    image=build('fp8',k,None)
    got=evaluate(plan(image),data)
    if got!=((w@x)*scale).astype('<f4').tobytes():
        raise ValueError('FP8 projection mismatch')
    return image,data,got


def case(mode,k):
    if mode=='fp8':
        return fp8_case(k)
    rng=np.random.default_rng(300+k)
    bits=rng.integers(0,16,(128,k),dtype='u1')
    codes=(bits[:,::2]+16*bits[:,1::2]).tobytes()
    table=None
    x=rng.integers(-10,11,k,dtype='i1')
    act=x.tobytes() if mode=='s8' else (x.astype('<f4').view('<u4')>>16).astype('<u2').tobytes()
    if mode=='s8':
        scale=rng.integers(1,10,128).astype('<f4')/64
        scales=scale.tobytes()
        w=(bits.astype('i4')+8)%16-8
        y=np.rint((w@x)*scale).clip(-128,127).astype('i1')
    else:
        if mode!='fp4':
            table=bytes(rng.permutation(np.frombuffer(E2M1,'u1')))
        values=np.array([decode(v) for v in (table or E2M1)])
        if mode=='g128':
            factors=rng.integers(1,10,(128,k//128)).astype('<f4')/64
            scales=factors.T.copy().tobytes()
            q=128
        else:
            raw=rng.integers(8,56,(128,k//16),dtype='u1')
            factors=np.array([decode(i) for i in range(256)])[raw]
            if mode=='g16':
                scales=raw.T.copy().tobytes()
            else:
                scales=raw.reshape(128,-1,2).transpose(1,0,2).copy().tobytes()
            q=16
        dot=(values[bits]*x).reshape(128,-1,q).sum(axis=2)
        y=(dot*factors).sum(axis=1).astype('<f4')
    image=build(mode,k,table)
    data=act+codes+bytes(512)+scales
    got=evaluate(plan(image),data)
    if y.tobytes()!=got:
        raise ValueError('projection mismatch')
    return image,data,got

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    dest=p.parse_args().out
    if dest:dest.mkdir()
    for mode in lowbit.FORMATS:
        for k in widths(mode):
            image,x,y=case(mode,k)
            print(mode,k,len(image),len(x),len(y),'bytes equal')
            if dest and k==(128 if mode=='fp8' else 256):
                fold=dest/mode
                fold.mkdir()
                for label,data in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                    (fold/label).write_bytes(data)
