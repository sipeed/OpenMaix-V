"""Paired marginal run times for two widths. Every sample has its own expected output."""
from pathlib import Path
from .burst_audit import columns
from .setup_audit import distribution,delta
import json
def summary(root):
    names=[name+'_'+str(n) for name in ('down2','down1024','o2','o1024') for n in (1,2)]
    raw,v=columns(root/'wide8.txt',names)
    d=dict(raw=raw)
    gains=[]
    for i,op in [(0,'down'),(4,'o')]:
        a=delta(v[i+1],v[i])
        b=delta(v[i+3],v[i+2])
        gains.append(delta(a,b))
        d[op]=dict(width512=distribution(a),width1024=distribution(b),saving=distribution(gains[-1]))
    d['joint_saving']=distribution([a+b for a,b in zip(*gains)])
    return d
if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
