"""Isolated masked attention for one 8-wide story head, after position rotation."""
from pathlib import Path
from .fraction import table
from .graph import build
from .device_sim import plan,evaluate
import numpy as np

def source():
    return (Path(__file__).resolve().parents[1]/'examples/flow/attention.omk').read_text()

def pack(q,k,v):
    n=len(k)
    if q.shape!=(8,) or not 1<=n<=8 or k.shape!=v.shape or k.shape!=(n,8):raise ValueError('shape')
    keys=np.pad(k,((0,8-n),(0,0)))
    values=np.pad(v,((0,8-n),(0,0)))
    coeff=np.full(8,np.log2(np.e)/np.sqrt(8))
    mask=np.where(np.arange(8)<n,0,-100)
    pad=np.array([0]+[1]*7)
    return np.concatenate([q,keys.ravel(),values.T.ravel(),coeff,mask,pad]).astype('<f4').tobytes()+table('exp2')+bytes(16)

def case(program,q,k,v):
    raw=pack(q,k,v)
    y=evaluate(program,raw)
    scores,p,value=np.frombuffer(y,'<f4').reshape(3,8)
    ref=k.astype('d')@q
    e=np.exp((ref-ref.max())/np.sqrt(8))
    prob=e/e.sum()
    err=np.array([max(abs(scores[:len(k)]-ref)),max(abs(p[:len(k)]-prob)),max(abs(value-prob@v))])
    if not (np.isfinite(err).all() and max(err)<2e-5 and np.all(p[len(k):]<1.e-10)):
        raise ValueError('attention mismatch')
    return raw,y,err

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path)
    root=a.parse_args().out
    if root:root.mkdir()
    image=build(source())
    prog=plan(image)
    errors=[]
    for n in range(1,9):
        for h in range(8):
            rng=np.random.default_rng(800*n+h)
            x,y,e=case(prog,*[rng.normal(size=shape).astype('<f4') for shape in [(8,),(n,8),(n,8)]])
            errors.append(e)
            if root and n in (1,4,8) and h==0:
                folder=root/str(n)
                folder.mkdir()
                for key,v in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                    (folder/key).write_bytes(v)
    print(len(image),len(x),len(y),len(errors),np.max(errors,axis=0))
