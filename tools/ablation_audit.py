"""Check the cyclic order, then compare layer increments matched by round."""
import json
from pathlib import Path
from statistics import median
from .engine_audit import audit

def summary(root):
    variants=['s6f','b_zc','c_teng4','d_io']
    names=[x+'_'+str(n) for x in variants for n in (1,2)]
    path=root/'ablate8.txt'
    raw=audit(path,names,60)
    times={k:[] for k in names}
    for line in path.read_text().splitlines():
        w=line.split()
        if w[0]=='call' and w[2]=='timed':times[w[1]].append(float(w[-1]))
    def stat(t):
        v=sorted(t)
        if len(v)!=60:raise ValueError('rounds')
        return dict(p10=v[5],median=median(v),p90=v[53],positive=sum(x>0 for x in v))
    def diff(a,b):return [x-y for x,y in zip(a,b)]
    cost={k:diff(times[k+'_2'],times[k+'_1']) for k in variants}
    saved={k:diff(cost['s6f'],cost[k]) for k in variants[1:]}
    return dict(raw=raw,cost={k:stat(v) for k,v in cost.items()},
                saved={k:stat(v) for k,v in saved.items()},
                halves={k:[median(v[:30]),median(v[30:])] for k,v in saved.items()})
if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
