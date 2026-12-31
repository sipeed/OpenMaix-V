"""BF16 inputs with fractional values and packed weight scales. No external compiler."""
import numpy as np
from pathlib import Path
from .check_lowbit import build,decode
from .public_cases import bf16_bits
from .device_sim import plan,evaluate

def case(kind,k,seed):
    rng=np.random.default_rng(seed)
    bits=rng.integers(0,16,(128,k),dtype='u1')
    packed=(bits[:,::2]+16*bits[:,1::2]).tobytes()
    x=bf16_bits(rng.standard_normal(k))
    lut=None
    if kind=='g128':
        lut=bytes(next(i for i in range(256) if decode(i)==(v if v<8 else v-16)) for v in range(16))
        factors=(rng.integers(32,320,(128,k//128)).astype('<f4')/16384).T.copy()
    elif kind=='fp4':
        q=rng.integers(24,64,(128,k//16),dtype='u1')
        factors=q.reshape(128,-1,2).transpose(1,0,2).copy()
    else:raise ValueError('mode')
    model=build(kind,k,lut)
    raw=x.tobytes()+packed+bytes(512)+factors.tobytes()
    return model,raw,evaluate(plan(model),raw)

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    seed=3202 if "--holdout" in sys.argv else 820
    root.mkdir()
    for kind in ('g128','fp4'):
        for k in (128,512,1024):
            d=root/(('group' if kind=='g128' else 'float')+str(k))
            d.mkdir()
            image,x,y=case(kind,k,seed+k)
            for key,v in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                (d/key).write_bytes(v)
            print(d,len(x),len(y))
