"""Only artificial inputs. No model weights or prompt data."""
from pathlib import Path
import argparse
import numpy as np
from .moe_calls import images
from .expert_graph import synthetic
from .multi_x import exercise
from .device_sim import plan,evaluate
from .qwen_ops import lut

def run(out):
    rng=np.random.default_rng(20261231)
    graphs=images()
    single=plan(graphs[1][1])
    for n,t in [(1,2),(4,4)]:
        exercise(4,t,out)
        synthetic(n,out)
        model=graphs[n][1]
        rows=[rng.standard_normal(1024).astype('<f4').tobytes()+lut() for _ in range(n)]
        x=b''.join(rows)
        y=evaluate(plan(model),x)
        if y!=b''.join(evaluate(single,row) for row in rows):raise ValueError('activation')
        print(n,len(model),len(x),len(y))
        if out:
            d=out/f'act{n}'
            d.mkdir()
            for name,data in [('model.axmodel',model),('X.bin',x),('want_Y.bin',y)]:
                (d/name).write_bytes(data)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:a.out.mkdir()
    run(a.out)
