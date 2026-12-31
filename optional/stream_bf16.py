"""Test one whole K per call on synthetic BF16 data with a nonzero starting sum."""
from tools.stream_bf16 import lower
from .link_rows import container
from .device_sim import plan,evaluate
from .bf16_cpu import raw,bf16_bits,image
import numpy as np
from pathlib import Path

def build(passes,cores):
    if cores not in (1,2,4):raise ValueError('cores')
    programs=[]
    parts=[]
    for i in range(cores):
        code,part,n=lower(passes,i)
        programs.append(code)
        parts.append(part)
    blob=container(programs,[1,cores*n//4],[1,cores*128],per_core=parts)
    if len(blob)>65536 or cores*n>6*1024*1024:
        raise ValueError('split into two calls or use fewer cores')
    return blob

def check(passes,cores,root=None):
    blob=build(passes,cores)
    exe=plan(blob)
    single=plan(image())
    rng=np.random.default_rng(1540+passes)
    x=bf16_bits(rng.normal(size=256*passes))
    data=y=b''
    for _ in range(cores):
        w=bf16_bits(rng.normal(size=(128,len(x))))
        acc=rng.normal(size=128).astype('<f4')
        for i in range(passes):
            s=slice(i*256,(i+1)*256)
            part=raw(x[s],w[:,s],acc)
            data+=part if i==0 else part[:-512]
            acc=np.frombuffer(evaluate(single,part),'<f4')
        y+=acc.tobytes()
    if evaluate(exe,data)!=y:raise ValueError('stream output mismatch')
    print(passes,cores,len(blob),len(data),len(y),flush=True)
    if root:
        d=root/f'k{256*passes}c{cores}'
        d.mkdir()
        for key,v in [('model.axmodel',blob),('X.bin',data),('want_Y.bin',y)]:
            (d/key).write_bytes(v)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:a.out.mkdir()
    for n in (2,10,16,38):
        for c in (1,2,4):
            if n==38 and c==4:continue
            check(n,c,a.out if (n,c) in [(10,4),(16,4),(38,2)] else None)
