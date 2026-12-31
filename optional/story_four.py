"""Compare two E2M1 encodings with the same original checkpoint, inputs and FP64 math."""
from .story_long import model,nearest,FOUR,GRID,quality,rollout
from pathlib import Path
import numpy as np
import argparse,json,story

def pack(x,mode):
    n=32 if mode=='mx' else 16
    a=np.pad(x,((0,0),(0,-x.shape[1]%n))).reshape(-1,n)*128.
    v=abs(a)
    peak=v.max(1,keepdims=True)
    if mode=='mx':
        e=np.where(peak==0,0,np.frexp(peak)[1]-3)
        candidates=[(e+d+7)*8 for d in (-1,0,1)]
    else:
        pos=np.searchsorted(GRID,peak/6).clip(8,119)
        pos=pos-((pos>8)&(abs(GRID[pos-1]-peak/6)<abs(GRID[pos]-peak/6)))
        candidates=[(pos+d).clip(8,119) for d in range(-5,6)]
    best=np.full_like(peak,np.inf)
    scale=np.zeros_like(peak,dtype='i4')
    for s in candidates:
        if np.any((s<1)|(s>126)):raise ValueError('candidate')
        z=GRID[s]*FOUR[nearest(v/GRID[s],FOUR)]
        err=((v-z)**2).sum(1,keepdims=True)
        scale=np.where(err<best,s,scale)
        best=np.minimum(err,best)
    if scale.min()<8 or scale.max()>119:raise ValueError('normal range')
    q=nearest(v/GRID[scale],FOUR)
    y=np.copysign(FOUR[q]*GRID[scale],a)/128
    if mode=='mx':
        stored=(scale//8-14+127).astype('u1')
        if not np.array_equal(np.ldexp(1.,stored.astype(int)-127),GRID[scale]/128):raise ValueError('lossy')
    return y.reshape(len(x),-1)[:,:x.shape[1]],len(scale),int(scale.min()),int(scale.max())

def compare(path):
    src=model(story.read(path,1056540,story.MODEL),'original')
    cases=[]
    for prefix in ([1],[1,291],[1,338],[1,385]):
        ids,y,_=rollout(src,prefix,512)
        cases.append((prefix,ids,y))
    data={}
    for mode in ('nv','mx'):
        counts=[]
        def quant(x):
            y,*stats=pack(x,mode)
            counts.append(stats)
            return y
        weights=quant(src[0]),[{k:v if k in ('a','f') else quant(v) for k,v in b.items()} for b in src[1]],src[2]
        stats={}
        for prefix,ids,base in cases:
            _,fixed,_=rollout(weights,prefix,512,ids)
            _,free,_=rollout(weights,prefix,512)
            r=quality(base,fixed,len(prefix)-1)
            r['free_first']=quality(base,free,len(prefix)-1)['first_mismatch']
            stats[str(prefix[-1])]=r
        data[mode]=dict(scales=sum(a[0] for a in counts),min_code=min(a[1] for a in counts),
                        max_code=max(a[2] for a in counts),runs=stats)
        print(mode,sum(a['same'] for a in stats.values()),[r['free_first'] for r in stats.values()],flush=True)
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    result=compare(a.model)
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
