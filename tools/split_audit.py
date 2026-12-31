"""Compare schedules for five tiles and repeated reads using matching rounds."""
from pathlib import Path
from .burst_audit import columns
from .setup_audit import distribution,delta
import json

def summary(root):
    variants=['down','down2','down3','o','o2','o3']
    names=[f'{w}_{t}' for w in variants for t in (1,2)]
    names+=[f'read{k}_{r}' for k in (2,4,8) for r in (1,2,3)]
    raw,v=columns(root/'blocks21.txt',names)
    d=dict(raw=raw)
    costs={w:delta(v[i*2+1],v[i*2]) for i,w in enumerate(variants)}
    for w,x in costs.items():
        d[w]=distribution(x)
        if w[-1].isdigit():d[w+'_saving']=distribution(delta(costs[w[:-1]],x))
    for w in ('down','o'):d[w+'3_minus_2']=distribution(delta(costs[w+'3'],costs[w+'2']))
    for i,k in enumerate((2,4,8)):
        a,b,c=v[12+3*i:15+3*i]
        t=distribution(delta(c,a,.5))
        d['read'+str(k)]=dict(second=distribution(delta(b,a)),third=distribution(delta(c,b)),average=t,
                               GB_per_s=47841.28/t['median'])
    return d

if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
