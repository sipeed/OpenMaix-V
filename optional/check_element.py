"""Compare the generated TENG and DAU files against scalar CPU answers."""
import argparse
from pathlib import Path
import numpy as np
from tools.element import compile_op,OPS
from .link_rows import container
from .device_sim import plan,evaluate

def case(name,n):
    lanes,sections,size,out=compile_op(name,n)
    image=container([lanes],[1,size//4],[1,out//4],sections)
    data=np.random.default_rng(1231+n).integers(1,16,size//4).astype('<f4')
    a=data[:n].tolist()
    raw=data.tobytes()
    if name in OPS:
        b=data[n:n*2].tolist()
        c=data[2*n:].tolist()
        if name=='sum':v=[sum(a)]+[0]*7
        if name=='squares':v=[sum(x*x for x in a)]+[0]*7
        if name=='add':v=[x+y for x,y in zip(a,b)]
        if name=='mul':v=[x*y for x,y in zip(a,b)]
        if name=='fma':v=[x*y+z for x,y,z in zip(a,b,c)]
        if name=='sqrt':v=[x**.5 for x in a]
        if name=='recip':v=[1/x for x in a]
        want=np.array(v,'<f4').tobytes()
    elif name=='pack16':
        want=b''.join(raw[j:j+16] for j in range(0,size,32))
    elif name=='prefix':want=bytes(512)+raw
    else:
        x,y,w=(8,4,4) if name=='scale128' else (16,32,1)
        want=b''.join(raw[base+w*(i*y+j):base+w*(i*y+j+1)] for base in range(0,size,x*y*w) for j in range(y) for i in range(x))
    result=evaluate(plan(image),raw)
    if result!=want:raise ValueError('different output')
    return image,raw,result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    dest=p.parse_args().out
    if dest:dest.mkdir()
    for op in [*OPS,'prefix','pack16','scale128','scale4']:
        for n in (128,512,4096):
            image,x,y=case(op,n)
            print(op,n,len(y),'bytes match')
            if dest and n==128:
                folder=dest/op
                folder.mkdir()
                for key,v in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                    (folder/key).write_bytes(v)
