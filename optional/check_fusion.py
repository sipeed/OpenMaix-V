"""Generate deterministic, weight-free examples of the five graph signatures."""
from pathlib import Path
import numpy as np
from .story_fused import NAMES,source
from .graph import build
from .device_sim import plan,evaluate
from .nonlinear import table
from .project_test import packed

def case(name,seed):
    model=build(source(name))
    rng=np.random.default_rng(seed)
    k=192 if name=='down' else 64
    blocks={'gate':3,'head':4}.get(name,1)
    x=rng.choice([-1.,1.],k).astype('<f4')
    w=rng.integers(-2,3,(blocks*128,k)).astype('<f4')/16
    if name in ('down','out'):
        residual=rng.integers(-8,8,64).astype('<f4')
        data=packed(x,w)[:2*k]+residual.tobytes()
        expected=residual+w[:64]@x
    else:
        gain=rng.choice([.5,1.,2.],64).astype('<f4')
        normalized=x*gain
        data=np.r_[x,gain,[1/64]*8,[1.e-5]*8].astype('<f4').tobytes()
        expected=w@normalized
        if name=='gate':
            data+=table('silu')+bytes(16)
            g,u=np.split(expected.astype('d'),2)
            expected=g*u/(1+np.exp(-g))
    for tile in np.split(w,blocks):
        data+=packed(x,tile)[2*k:]
    result=evaluate(plan(model),data)
    error=np.abs(np.frombuffer(result,'<f4')-expected).max()
    if not np.isfinite(error) or error>(.001 if name=='gate' else 0):
        raise ValueError(name)
    return model,data,result,error

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    dest=p.parse_args().out
    if dest:dest.mkdir()
    for name in NAMES:
        for i in range(3):
            model,data,y,err=case(name,800+i)
            print(name,i,len(data),len(y),float(err))
            if dest and i==0:
                d=dest/name
                d.mkdir()
                for key,v in [('model.axmodel',model),('X.bin',data),('want_Y.bin',y)]:
                    (d/key).write_bytes(v)
