"""Add fused rotation and disjoint per-head attention to a fused story folder."""
from pathlib import Path
import numpy as np
from .fraction import table
from .check_attention import source as attention_source
from .story_fused import source
from .parallel_graph import build

def rotation():
    return source('qkv').split('squares')[0]+'''input W1 bf16 8192
input P1 f32 256
input Cos f32 128
input Sin f32 128
'''+source('qkv').split('return')[0].split('input P0 f32 256\n')[1]+'''project Pair A W1 P1
mul First H0 Cos
fma Y Pair Sin First
return Y
'''

def files(count):
    angles=np.arange(8)[:,None]/np.power(10000.,(np.arange(128)%8//2*2)/8.)
    cs=np.cos(angles)
    sn=np.sin(angles)*np.where(np.arange(128)%2==0,-1,1)
    cs[:,96:]=1
    sn[:,96:]=0
    return {'rotate.axmodel':build(rotation(),1),'rotate.omk':rotation().encode(),
            f'attend{count}.axmodel':build(attention_source(),count),
            'position.bin':np.hstack((cs,sn)).astype('<f4').tobytes(),
            'exponent.bin':table('exp2')+bytes(16)}

if __name__=='__main__':
    import argparse,hashlib
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    items=files(1)
    for n in (2,4):items[f'attend{n}.axmodel']=build(attention_source(),n)
    for key,payload in items.items():
        print(key,len(payload),hashlib.md5(payload).hexdigest())
        with (args.folder/key).open('xb') as f:f.write(payload)
