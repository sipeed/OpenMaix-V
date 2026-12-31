"""Compile stories260K projections and pack their model data with the OpenMaix compiler."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import story
from tools.projection import compile_tile
from .project_test import audit,packed
from .project_idma import build as linked

def build(model):
    table,blocks,norm=story.weights(story.read(model,1056540,story.MODEL))
    files={}
    scales=[norm]
    for k in (64,192):
        lanes=compile_tile(k)
        audit(lanes,k)
        files[f'project{k}.axmodel']=linked(k)
    tiles=[]
    index=[]
    def add(name,*weights):
        matrix=np.concatenate(weights,axis=0).astype('<f4')
        n,k=matrix.shape
        width=(k+63)//64*64
        for j in range(0,n,128):
            w=np.zeros((128,width),'<f4')
            rows=min(n-j,128)
            w[:rows,:k]=matrix[j:j+rows]
            payload=packed(np.zeros(width,'f'),w)[2*width:]
            index.append(dict(name=name,first=j,rows=rows,k=k,width=width,bytes=len(payload)))
            tiles.append(payload)
    for i,b in enumerate(blocks):
        scales.extend([b['a'][0],b['f'][0]])
        add(f'{i}.qkv',b['q'],b['k'],b['v'])
        add(f'{i}.out',b['o'])
        add(f'{i}.gate_up',b['gate'],b['up'])
        add(f'{i}.down',b['down'])
    add('head',table)
    if len(tiles)!=34:
        raise ValueError('schedule')
    files['weights.bin']=np.asarray(table,'<f4').tobytes()+np.asarray(scales,'<f4').tobytes()+b''.join(tiles)
    files['manifest.json']=json.dumps(dict(source=story.MODEL,tiles=index,
        sha256={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}),indent=2).encode()
    return files

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    files=build(args.model)
    args.out.mkdir()
    for name,data in files.items():
        (args.out/name).write_bytes(data)
        print(hashlib.md5(data).hexdigest(),len(data),name)
