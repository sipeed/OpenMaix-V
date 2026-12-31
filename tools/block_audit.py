"""Measure element groups and requested bytes using matched timing rounds."""
from pathlib import Path
from .burst_audit import columns
from .setup_audit import distribution,delta
import json

def summary(root):
    kinds='rope ropep swiglu swiglup res resp rms'.split()
    sizes=[12,38,76,152]
    names=[f'{k}_{r}' for k in kinds for r in (1,9)]
    names+=[f'zb_sdma_t{n}' for n in sizes]+['zb_both_t12','zb_both_t38']
    raw,v=columns(root/'blocks20.txt',names)
    d=dict(raw=raw)
    costs={k:delta(v[2*j+1],v[2*j],1/8) for j,k in enumerate(kinds)}
    for k,t in costs.items():d[k+'_us']=distribution(t)
    for k in ('rope','swiglu','res'):d[k+'_saved_us']=distribution(delta(costs[k],costs[k+'p']))
    for i,j in [(0,1),(1,2),(2,3),(0,3)]:
        extra=(sizes[j]-sizes[i])*4*5*37376
        t=distribution(delta(v[14+j],v[14+i]))
        d[f't{sizes[i]}_to_{sizes[j]}']=dict(bytes=extra,delta_us=t,GB_per_s=extra/t['median']/1000)
    return d

if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
