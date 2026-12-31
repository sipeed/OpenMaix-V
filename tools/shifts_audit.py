"""Pair layer counts within each round before comparing the three schedules."""
from pathlib import Path
from .burst_audit import columns
from .setup_audit import distribution,delta
import json

def summary(root):
    labels=['s6f','s7f','s8f']
    names=[x+'_'+str(n) for x in labels for n in (1,2)]
    raw,v=columns(root/'shifts6.txt',names)
    d=dict(raw=raw)
    cost={k:delta(v[2*j+1],v[2*j]) for j,k in enumerate(labels)}
    for k,values in cost.items():d[k]=distribution(values)
    for a,b in [('s6f','s7f'),('s7f','s8f'),('s6f','s8f')]:
        d[a+'_minus_'+b]=distribution(delta(cost[a],cost[b]))
        for n in (1,2):
            t=[v[names.index(k+'_'+str(n))] for k in (a,b)]
            d[a+'_minus_'+b+'_direct_'+str(n)]=distribution(delta(*t,1/n))
    return d
if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
