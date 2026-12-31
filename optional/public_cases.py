"""Numeric reference for matrix checksum test cases.
The large cases use host NumPy arithmetic only. See check_vectors for device tiles.
"""
import numpy as np
from .check_vectors import xorshift64star,uniform,decode
from tools.idma import crc

def bf16_bits(values):
    frac,exponent=np.frexp(values.astype('d'))
    rounded=np.ldexp(np.rint(frac*256),exponent-8).astype('<f4')
    return (rounded.view('<u4')>>16).astype('<u2')

def product(rng,mode,a,n,scale,observe=None,*,paired=False,grouped=False):
    b,k=a.shape
    coded=mode=='codes'
    packed=np.fromiter((next(rng)&255 for _ in range(n*k//(4 if coded else 2))),dtype='u1')
    if observe is not None:
        observe.append(packed.copy())
    if coded:
        table=(np.arange(256,dtype='<u2')*40503)^0x5a3c
        packed=table[packed].view('u1')
    ids=np.stack([packed%16,packed//16],axis=1).reshape(n,k)
    channels=1536 if mode=='s8' else 512
    groups=(k+511)//512*512
    if mode in ('g128','codes'):
        factors=uniform(rng,n*groups//128,32,320).reshape(n,-1)/16384
        if observe is not None:observe.append(factors.copy())
    if mode=='fp4':
        grid=np.array([decode(i) for i in range(256)])
        raw=uniform(rng,n*groups//16,24,64).reshape(n,-1)
        if observe is not None:observe.append(raw.copy())
        factors=grid[raw]
    acc=None
    left=a.astype('d')
    for j in range(0,k,channels):
        right=min(j+channels,k)
        group=ids[:,j:right]
        if mode=='fp4':
            weight=np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])[group]
            weight*=np.repeat(factors[:,j//16:right//16],16,axis=1)
        else:
            weight=((group.astype('i2')+8)%16-8).astype('d')
            if mode!='s8':
                weight*=np.repeat(factors[:,j//128:right//128],128,axis=1)
        if grouped:
            if mode!='g128':raise ValueError('grouped pass requires g128')
            from .group_dot import dot as group_dot
            # An intermediate pass emits its own FP32 result. Only the last
            # pass uses the previous partial as an initial accumulator.
            base=acc if right==k else None
            w=((group.astype('i2')+8)%16-8).astype('d')
            scales=factors[:,j//128:right//128]
            y=np.stack([group_dot(row[j:right],w,scales,None if base is None else base[t])
                        for t,row in enumerate(left)])
            if base is not None:acc=None
        elif paired:
            if mode!='fp4':raise ValueError('paired reduction requires FP4')
            from .float_dot import dot
            raw_weight=np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])[group]
            y=np.stack([dot(row[j:right],raw_weight,factors[:,j//16:right//16]) for row in left])
        else:
            y=left[:,j:right]@weight.T
        if mode=='s8':
            y=y.astype('f')*np.float32(scale)
        if right<k:
            y=y.astype("f")
        if acc is not None:
            y=y+acc
        acc=y.astype('f')
    if mode=='s8':
        return np.rint(acc).clip(-128,127).astype('i1')
    return bf16_bits(y)

def initial(rng,mode,b,k):
    if mode=='s8':
        return uniform(rng,b*k,-20,21).reshape(b,k)
    return uniform(rng,b*k,-256,257).reshape(b,k)/128

CASES=[
 ('s8',1,1024,1024,0xa0e293f5),('s8',8,2048,4096,0xe8e20a78),('s8',64,2048,4096,0x16112e22),
 ('s8',256,2048,4096,0x22a573ef),('s8',256,3072,2048,0x2c2dbec3),('s8',2048,2048,1024,0xc3356806),
 ('g128',12,1024,256,0x999f7317),('g128',1,2048,8192,0x6971e82a),('g128',64,4096,2048,0xc702a680),
 ('codes',64,2048,1024,0xbe0a937e),('fp4',64,2048,4096,0xd56d551f),('fp4',256,3072,2048,0x755d81de),
 ('g128',12,128,256,0x64352c7f),('fp4',12,640,256,0x1b0a3fc3)]

def main():
    for mode,b,k,n,target in CASES:
        rng=xorshift64star()
        a=initial(rng,mode,b,k)
        result=product(rng,mode,a,n,.02 if b==1 else .015)
        got=crc(result.tobytes())
        print(mode,b,k,n,hex(got),hex(target),got==target,flush=True)
        if got!=target:raise ValueError('matrix vector mismatch')

if __name__=='__main__':main()
