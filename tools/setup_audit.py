"""Pair rows within each round. P10 and P90 use nearest ranks."""
from pathlib import Path
from statistics import median
from .burst_audit import columns
import json

def distribution(v):
    v=sorted(v)
    if len(v)!=30:raise ValueError('rounds')
    return dict(p10=v[2],median=median(v),p90=v[26],positive=sum(x>0 for x in v))

def delta(x,y,scale=1):
    return [(a-b)*scale for a,b in zip(x,y)]

def summary(root):
    names=[op+'_'+n+'_0' for op in ('nop','ldi','mv') for n in ('1','1025')]
    names+=['nop_1_'+str(n) for n in (2048,8192,16384)]
    raw,v=columns(root/'cfg9.txt',names)
    result=dict(raw=raw)
    costs=[delta(v[j+1],v[j],1/1024) for j in (0,2,4)]
    for op,c in zip(('nop','ldi','mv'),costs):
        result[op+'_iteration_us']=distribution(c)
        if op!='nop':result[op+'_extra_ns']=distribution(delta(c,costs[0],1000/8))
    for name,times in zip(names[6:],v[6:]):
        result[name+'_delta_us']=distribution(delta(times,v[0]))
    return result

if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
