"""Retain the first two prompt embeddings and the first layer only."""
from pathlib import Path
from .qwen_source import digest
from .qwen_audit import PROMPT
import argparse,shutil
import numpy as np

def extract(src,dst,mode):
    scale=16 if mode=='fp4' else 32
    raw=np.memmap(src/'weights.bin',mode='r',dtype='u1')
    idx=np.loadtxt(src/'offsets.txt',dtype='i8')
    if idx.shape!=(398,2) or idx[1,0]!=151936*(1280+2560//scale):raise ValueError('offsets')
    if np.fromfile(src/'prompt.i32','<i4').tolist()!=PROMPT:raise ValueError('prompt')
    if (src/'format.txt').exists() and (src/'format.txt').read_text().strip()!=mode:raise ValueError('format')
    rows=PROMPT[:2]+[0]*126
    c=raw[:151936*1280].reshape(151936,-1)[rows]
    s=raw[151936*1280:idx[1,0]].reshape(151936,-1)[rows]
    c[2:]=0
    s[2:]=0
    sizes=idx[:13].copy()
    sizes[0,1]=128*2560
    sizes[1:,0]-=idx[1,0]-c.size-s.size
    dst.mkdir(mode=0o700)
    with (dst/'weights.bin').open('xb') as f:
        c.tofile(f)
        s.tofile(f)
        raw[idx[1,0]:idx[13,0]].tofile(f)
    np.savetxt(dst/'offsets.txt',sizes,fmt='%d')
    (dst/'format.txt').write_text(mode+'\n')
    for k in ['prompt.i32','position.f32','silu.bin','exp2.bin']+[p.name for p in src.glob('*.axmodel')]:
        shutil.copyfile(src/k,dst/k)
    (dst/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in sorted(dst.iterdir())))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('dst',type=Path)
    p.add_argument('mode',choices=['mx4','fp4'])
    a=p.parse_args()
    extract(a.src,a.dst,a.mode)
