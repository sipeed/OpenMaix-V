"""Check merged projections against separate 512-row calls on synthetic inputs."""
from .shared_x import build,plan,evaluate
from pathlib import Path
import numpy as np

def exercise(k,t,out=None):
    rng=np.random.default_rng(332*k+t)
    x=(rng.standard_normal(k*512).astype('<f4').view('<u4')>>16).astype('<u2').tobytes()
    chunks=[b''.join(rng.bytes(32768)+bytes(512)+rng.integers(8,96,4096,'u1').tobytes()
                     for j in range(4*k)) for i in range(t)]
    old=plan(build(k))
    expected=b''.join(evaluate(old,x+c) for c in chunks)
    raw=x+b''.join(chunks)
    model=build(k,t)
    actual=evaluate(plan(model),raw)
    if actual!=expected:raise ValueError('merged output differs')
    print(k,t,len(model),len(raw),len(actual),flush=True)
    if out:
        folder=out/f'{k}x{t}'
        folder.mkdir()
        for name,data in [('model.axmodel',model),('X.bin',raw),('want_Y.bin',expected)]:
            (folder/name).write_bytes(data)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:a.out.mkdir()
    for k,t in [(5,2),(5,3),(5,4),(8,2),(8,3)]:exercise(k,t,a.out)
