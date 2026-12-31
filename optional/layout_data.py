"""Finite small cases isolating packed scales, codes and input positions."""
from .low_precision import case
from .device_sim import plan,evaluate
from .public_cases import bf16_bits
from pathlib import Path
import numpy as np
import hashlib

EXPECTED={'codes': 'ecc9df226dfb8b6a04074a33206fb4f6bb0a320bd8719f781bd2dcb5d6120ba3', 'constant': '5bf7f1786aea2649ccac38d79c5805fed9c78750c2289220c322da5d810e343b', 'even': '4911f1464882d3b6b62f45ad47fe2c1725795807038e143e3af68e458b57f5fb', 'odd': '2a6b8b9a48cb00eae46bded69422ec11475b8b2e5e9a79b176f811b86045fa38', 'column': 'e85cb44d65aa123ff0551c0cb747aecbcb0bd3eeeaec1c2bc688dafc60302797', 'basis': '6fdb67abbe287e86e4ab0773b8575458b2dd9802f376913d8e34bb9d3fb1c8b0'}

def fixtures():
    model,_,_=case('fp4',128,948)
    prog=plan(model)
    for name in ['codes','constant','even','odd','column','basis']:
        x=np.zeros(128)
        codes=np.full((128,128),2,dtype='u1')
        scales=np.full(1024,56,dtype='u1')
        if name=='codes':
            codes[:]=np.arange(128)[:,None]%16
            x[0]=1
        if name=='constant':
            x[:]=1
        if name in ('even','odd'):
            x[int(name=='odd')*16]=1
            scales[:]=24+np.arange(1024)%40
        if name=='column':
            x[::16]=2.**np.arange(8)
            scales[:]=48+np.arange(1024)//32
        if name=='basis':
            x[:]=np.arange(1,129)
            codes[:]=0
            np.fill_diagonal(codes,2)
        raw=bf16_bits(x).tobytes()+(codes[:,::2]+16*codes[:,1::2]).tobytes()+bytes(512)+scales.tobytes()
        y=evaluate(prog,raw)
        if hashlib.sha256(y).hexdigest()!=EXPECTED[name]:raise ValueError(name)
        yield name,model,raw,y

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    root.mkdir()
    for name,model,x,y in fixtures():
        d=root/name
        d.mkdir()
        for key,v in [('model.axmodel',model),('X.bin',x),('want_Y.bin',y)]:
            (d/key).write_bytes(v)
