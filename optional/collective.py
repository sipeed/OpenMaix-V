"""Compile collective result expressions over shared X and independent per-core Y.
This preserves per-slice addition order. It does not measure peer traffic or latency.
"""
import sys
from pathlib import Path
import argparse
import numpy as np
from tools.graphc import schedule
from tools.element import fp
from tools.projection import words,local
from .device_sim import plan,evaluate
from .link_rows import container

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'maix-bench'))
from cases import CASES
from plans import PLANS,play

class Expr(tuple):
    def __add__(self,other):
        return Expr((self,other))

def build(name,cores):
    if name not in PLANS or cores not in CASES[name].cores:raise ValueError('collective')
    row=16384
    symbolic=play(PLANS[name](cores,cores),[[Expr((i,))]*cores for i in range(cores)])
    programs=[]
    buffers=[]
    for core,pieces in enumerate(symbolic):
        inputs=[]
        offsets=[]
        outputs=[]
        jobs=[]
        cache={}
        cursor=0x70000
        def emit(tree,start,size):
            nonlocal cursor
            if len(tree)==1:
                src,=tree
                if src not in cache:
                    cache[src]=cursor
                    offsets.append(row*src)
                    inputs.append((cursor,row))
                    cursor+=row
                return cache[src]+start
            a,b=[emit(child,start,size) for child in tree]
            _,ports,_,_=fp('add',size//4)
            for p,address in [(0,a),(2,b),(4,cursor)]:
                ports[p]=words(local(address,size))
            jobs.append((5,ports))
            cursor+=size
            return cursor-size
        i=0
        while i<cores:
            j=i+1
            while j<cores and pieces[i]==pieces[j]:j+=1
            length=(j-i)*row//cores
            outputs.append((emit(pieces[i],i*row//cores,length),length))
            i=j
        if cursor>0x90000:raise ValueError('scratch limit')
        code,data,_,_=schedule(inputs,jobs,outputs,offsets,core*row,compact=True)
        programs.append(code)
        buffers.append(data)
    size=[1,4096*cores]
    return container(programs,size,size,per_core=buffers)

def check(name,n,folder=None):
    image=build(name,n)
    runner=plan(image)
    case=CASES[name]
    feeds=case.feeds(n,3)
    feeds.append(dict(X=np.random.default_rng(914).normal(size=(n,4096)).astype('<f4')))
    for i,feed in enumerate(feeds):
        x=feed['X'].tobytes()
        y=evaluate(runner,x)
        expected=np.asarray(play(PLANS[name](n,4096),feed['X']),'<f4').tobytes()
        if y!=expected or (i<3 and y!=case.answer(feed,n)['Y'].tobytes()):
            raise ValueError('collective mismatch')
        if folder and i==0:
            d=folder/f'{name}_{n}'
            d.mkdir()
            for key,v in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                (d/key).write_bytes(v)
    print(name,n,len(image),len(feeds),'match')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--case',choices=sorted(PLANS))
    a=p.parse_args()
    if a.out:a.out.mkdir()
    for name in ([a.case] if a.case else PLANS):
        for n in CASES[name].cores:check(name,n,a.out)
