"""Dense integer checks with distinct weights for each projection output."""
from pathlib import Path
import argparse
import numpy as np
from .groups import text
from .graph import build
from .project_test import packed
from .device_sim import plan,evaluate

def case(count,seed):
    image=build(text(count))
    rng=np.random.default_rng(seed)
    a=rng.integers(1,9,64).astype('<f4')
    weights=rng.integers(-8,9,(count,128,64)).astype('<f4')
    parts=[packed(a,w) for w in weights]
    data=parts[0]+b''.join(p[128:] for p in parts[1:])
    want=(weights@a).tobytes()
    if evaluate(plan(image),data)!=want:
        raise ValueError('group mismatch')
    return image,data,want

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    dest=p.parse_args().out
    if dest:dest.mkdir()
    for m in (3,4):
        for s in (0,1,2,3):
            image,x,y=case(m,s)
            print(m,s,len(x),len(y),'match')
            if dest and not s:
                folder=dest/f'group{m}'
                folder.mkdir()
                for name,data in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                    (folder/name).write_bytes(data)
