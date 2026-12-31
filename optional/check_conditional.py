"""Branch and loop examples driven by the first int32 in X, reused across calls."""
from pathlib import Path
from tools.conditional import lower
from .device_sim import plan,evaluate
from .link_rows import container
from .collective import CASES
import numpy as np
import argparse

def build(name):
    lanes,data,n,m=lower(name)
    return container([lanes],[1,n//4],[1,m//4],data)

def pack(name,f):
    x=f['X']
    if name=='branch':
        value=int(f['flag'][0])
        b,c=f['D'],-np.ones_like(x)
    elif name=='loop':
        value=int(f['count'][0])
        if not 0<=value<=400:raise ValueError('count outside 0..400')
        b,c=np.ones_like(x),np.zeros_like(x)
    else:raise ValueError(name)
    return np.array([value]+[0]*7,'<i4').tobytes()+b''.join(v.astype('<f4').tobytes() for v in (x,b,c))

def check(name,folder=None):
    blob=build(name)
    prog=plan(blob)
    case=CASES[name]
    feeds=case.feeds(1,4)
    if name=='loop':
        feeds.extend(dict(count=[j],X=feeds[0]['X']) for j in (0,1,399))
    for i,f in enumerate(feeds):
        x=pack(name,f)
        y=evaluate(prog,x)
        wanted=case.answer(f,1)['Y']
        if y!=wanted.tobytes():raise ValueError('conditional mismatch')
        if folder:
            d=folder/f'{name}{i}'
            d.mkdir()
            for key,v in [('model.axmodel',blob),('X.bin',x),('want_Y.bin',y)]:
                (d/key).write_bytes(v)
    print(name,len(blob),len(feeds),'match')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    root=p.parse_args().out
    if root:root.mkdir()
    for name in ('branch','loop'):check(name,root)
