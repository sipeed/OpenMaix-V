"""Disjoint output ranges for two or four cores, using the same packed X/Y."""
import argparse
import hashlib
from pathlib import Path
from tools.graphc import schedule
from tools.projection import array,ACT,WEIGHT,PARAM,OUT,local,words
from .link_rows import container
from .device_sim import plan,evaluate
from .check_groups import case

def build(count,cores):
    if not (count,cores) in ((3,2),(4,2),(4,4)):
        raise ValueError('expected three or four blocks on two cores, or four on four')
    programs=[]
    sections=[]
    for i in range(cores):
        inputs=[(ACT,128)]
        offsets=[0]
        outputs=[]
        jobs=[]
        left=i*count//cores
        right=(i+1)*count//cores
        for j in range(left,right):
            addr=WEIGHT+(j-left)*17408
            target=OUT+(j-left)*512
            op=array(64)
            op[2]=words(local(addr,32,[(128,8),(32,4),(1024,16)],addr+16384)+local(addr+16384,1024))
            op[4]=words(local(target,512))
            jobs.append((1,op))
            inputs.append((addr,17408))
            offsets.append(128+j*17408)
            outputs.append((target,512))
        lanes,data,_,_=schedule(inputs,jobs,outputs,offsets,left*512)
        programs.append(lanes)
        sections.append(data)
    return container(programs,[1,32+4352*count],[1,128*count],per_core=sections)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    folder=p.parse_args().out
    if folder:folder.mkdir()
    for m,c in ((3,2),(4,2),(4,4)):
        image=build(m,c)
        programs=plan(image)
        for seed in range(4):
            _,x,want=case(m,seed)
            if evaluate(programs,x)!=want:
                raise ValueError('different result')
        print(m,c,len(image),hashlib.md5(image).hexdigest(),'4/4')
        if folder:(folder/f'g{m}c{c}.axmodel').write_bytes(image)
