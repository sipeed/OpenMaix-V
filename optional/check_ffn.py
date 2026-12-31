"""Compile two input projections, gated activation and output projection in one graph."""
from pathlib import Path
import numpy as np
from .low_precision import case as projection
from .public_cases import bf16_bits
from .fused_cases import host_float
from .device_sim import plan,evaluate
from .graph import build
from .nonlinear import table,apply,outside
from .wide_reference import dense

def source(kind,k):
    q=4 if kind=='g128' else 8
    header=f'input X bf16 {k}\ninput T u8 1728\n'
    for name,n in [('G',k),('U',k),('D',128)]:
        header+=f'input W{name} u8 {64*n}\ninput P{name} u8 {512+q*n}\n'
    return header+f'''{kind}.bf16 Gate X WG PG
{kind}.bf16 Up X WU PU
silu.bf16 Activation Gate T
mul.bf16 Hidden Activation Up
{kind}.f32 Down Hidden WD PD
return Gate Up Hidden Down
'''

def case(kind,k,seed):
    image=build(source(kind,k))
    operands=[]
    for j,n in enumerate((k,k,128)):
        _,raw,_=projection(kind,n,seed+j)
        if j==0:
            t=table('silu')
            data=raw[:2*k]+t+bytes(16)
            a=host_float(np.frombuffer(raw[:2*k],'<u2'))[None,:]
        packed=raw[2*n:]
        data+=packed
        w=np.frombuffer(packed[:64*n],'u1')
        buf=packed[64*n+512:]
        if kind=='fp4':
            q=np.frombuffer(buf,'u1').reshape(-1,128,2).transpose(1,0,2).reshape(128,-1).astype('i4')
        else:
            q=np.frombuffer(buf,'<f4').reshape(-1,128).T.astype('d')
        operands.append((w,q))
    def bf(x):return host_float(bf16_bits(x))
    g,u=[dense(a,v,kind) for v in operands[:2]]
    if kind=='g128':
        from .scalar_g128 import reference
    else:
        from .scalar_fp4 import reference
    gate,up=[bf(reference(a,v)) for v in operands[:2]]
    exact=dense(g*u*np.exp(-np.logaddexp(0,-g)),operands[2],kind)
    h=bf(bf(apply(gate,t,outside('silu')))*up)
    down=reference(h,operands[2])
    want=b''.join(bf16_bits(v).tobytes() for v in (gate,up,h))+down.tobytes()
    y=evaluate(plan(image),data)
    if y!=want:raise ValueError('feedforward mismatch')
    error=float(np.linalg.norm(down-exact)/np.linalg.norm(exact))
    if not np.isfinite(error) or error>.02:raise ValueError('relative L2')
    return image,data,y,error

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    root=p.parse_args().out
    if root:root.mkdir()
    for kind in ('g128','fp4'):
        for k in (128,256,512):
            errors=[]
            for seed in (251,611,943):
                model,x,y,error=case(kind,k,seed)
                errors.append(error)
                if root and seed==251 and k==512:
                    folder=root/kind
                    folder.mkdir()
                    for key,v in [('model.axmodel',model),('X.bin',x),('want_Y.bin',y),('graph.omk',source(kind,k).encode())]:
                        (folder/key).write_bytes(v)
            print(kind,k,len(model),len(x),len(y),'max relative L2',max(errors))
