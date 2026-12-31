"""Verify every BF16 tile by reconstructing its arguments from the pinned model."""
from pathlib import Path
import argparse
import json
import numpy as np
from .project_test import unpack
import story

def verify(raw,folder):
    embedding,blocks,norm=story.weights(story.read(raw,1056540,story.MODEL))
    doc=json.loads((folder/'manifest.json').read_text())
    data=(folder/'weights.bin').read_bytes()
    want=[norm]
    projections={'head':np.array(embedding,dtype='f')}
    for i,b in enumerate(blocks):
        want.extend([b['a'][0],b['f'][0]])
        for label,mats in [('qkv',['q','k','v']),('out',['o']),('gate_up',['gate','up']),('down',['down'])]:
            projections[f'{i}.{label}']=np.vstack([b[key] for key in mats]).astype('f')
    start=np.array(embedding,'<f4').tobytes()+np.array(want,'<f4').tobytes()
    if not data.startswith(start):
        raise ValueError('embedding or RMS scales')
    pos=len(start)
    filled={}
    for tile in doc['tiles']:
        key=tile['name']
        w=projections[key]
        n,k=w.shape
        first=filled.get(key,0)
        last=min(first+128,n)
        width=tile['width']
        if tile['k']!=k or tile['first']!=first or tile['rows']!=last-first or width not in (64,192):
            raise ValueError('tile metadata')
        buf=data[pos:pos+tile['bytes']]
        if buf[-1024:]!=bytes(512)+np.ones(128,'<f4').tobytes():
            raise ValueError('bad bias or scale')
        y=unpack(buf[:-1024]).reshape(128,width)
        expected=np.zeros_like(y)
        z=w[first:last].astype('d')
        mantissa,exp=np.frexp(z)
        expected[:last-first,:k]=np.ldexp(np.rint(256*mantissa),exp-8)
        if not np.array_equal(y,expected):
            raise ValueError('weight or padding mismatch')
        filled[key]=last
        pos+=len(buf)
    if pos!=len(data) or filled!={k:len(w) for k,w in projections.items()}:
        raise ValueError('missing or excess data')
    print(len(filled),'projections',len(doc['tiles']),'tiles',pos,'bytes checked')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    verify(args.raw,args.folder)
