"""Positive scalar powers via two existing fraction tables."""
from .packed_heads import sources
from .qwen_ops import FLOW,replicate
from .fraction import table
from .device_sim import evaluate,plan,parse
from .public_cases import bf16_bits
import numpy as np

def source(name):
    text=(FLOW/'rms.omk').read_text().replace('$N','2560') if name=='rms' else sources()[name]
    return transform(text,name)

def transform(text,name):
    n=2 if name in ('rot2','value2') else 1
    for i in range(n):
        j='' if n==1 else str(i)
        if name in ('value2','value128'):
            old=f'recip Inv{j} Safe{j}'
            var,target=f'Safe{j}',f'Inv{j}'
        else:
            old=f'sqrt Root{j} Variance{j}\nrecip Inverse{j} Root{j}'
            var,target=f'Variance{j}',f'Inverse{j}'
        if old not in text:raise ValueError('template')
        text=text.replace(old,f'log2 Lg{j} {var} LogTable\nmul Neg{j} Lg{j} Power\nexp2 {target} Neg{j} ExpTable')
    lines=text.splitlines()
    k=max(i for i,line in enumerate(lines) if line.startswith('input '))+1
    lines[k:k]=['input Power f32 8','input LogTable u8 1728','input ExpTable u8 1728']
    return '\n'.join(lines)

def extra(name):
    power=-1 if name in ('value2','value128') else -.5
    return np.full(8,power,'<f4').tobytes()+table('log2')+bytes(16)+table('exp2')+bytes(16)

def test(name,d,out):
    cores=1 if name=='rms' else 4
    model=replicate(source(name),cores)
    x=(d/'X.bin').read_bytes()
    width=len(x)//cores
    raw=b''.join(x[j:j+width]+extra(name) for j in range(0,len(x),width))
    y=evaluate(plan(model),raw)
    a=np.frombuffer((d/'want_Y.bin').read_bytes(),'<f4')
    b=np.frombuffer(y,'<f4')
    print(name,d.name,len(model),parse(model)[1:3],abs(a-b).max(),(bf16_bits(a)!=bf16_bits(b)).sum())
    if out:
        dest=out/d.name
        dest.mkdir()
        for key,v in [('model.axmodel',model),('X.bin',raw),('want_Y.bin',y)]:
            (dest/key).write_bytes(v)

if __name__=='__main__':
    from pathlib import Path
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('norms',type=Path)
    p.add_argument('heads',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.mkdir(mode=0o700)
    for i in (0,1):
        for j in (0,1):test('rms',a.norms/f'layer{i}_norm{j}',a.out)
    for k in ['rot2','value2']:test(k,a.heads/k,a.out)
