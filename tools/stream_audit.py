"""Pair projection and memory-transfer durations within each rotating round."""
from pathlib import Path
from .burst_audit import columns
from .setup_audit import distribution,delta
import json

def summary(root):
    variants=['2','4','4s','8']
    projections=['gu','down','o','qkv']
    names=[f'stream{w}_{t}' for t in (32,128) for w in variants]
    names+=[f'{k}_{r}' for k in projections for r in (1,2)]+['cache_1','cache_9']
    raw,v=columns(root/'blocks18.txt',names)
    d=dict(raw=raw)
    extra=96*4*5*37376
    times=[delta(v[i+4],v[i]) for i in range(4)]
    for w,paired in zip(variants,times):
        t=distribution(paired)
        d['stream'+w]=dict(bytes=extra,delta_us=t,GB_per_s=extra/t['median']/1000,
            saving_over_two=distribution(delta(times[0],paired)))
    for j,k in enumerate(projections):
        d[k+'_us']=distribution(delta(v[9+j*2],v[8+j*2]))
    d['cache_us']=distribution(delta(v[-1],v[-2],1/8))
    return d
if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
