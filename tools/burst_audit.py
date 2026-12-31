"""Recompute four-core paired medians. Each timed round starts one graph later."""
from pathlib import Path
from statistics import median
from .engine_audit import audit
import json

def columns(path,names):
    raw=audit(path,names,30)
    times={name:[] for name in names}
    for line in path.read_text().splitlines():
        w=line.split()
        if w[0]=='call' and w[2]=='timed':times[w[1]].append(float(w[-1]))
    return raw,[times[name] for name in names]

def summary(root):
    rings,a=columns(root/'sync8times.txt',['ring8_1','ring8_36'])
    layers=[(x-y)/35 for x,y in zip(a[1],a[0])]
    names='qkv_loop zb_both_t12 zb_sdma_t12 zb_conv_t12 both zb_both_t38 zb_sdma_t38 zb_conv_t38'.split()
    bursts,v=columns(root/'zb8times.txt',names)
    result=dict(rings=rings,bursts=bursts,per_extra_ring_us=median(layers),
                positive_rings=sum(x>0 for x in layers))
    for j in (0,4):
        savings=[(x-y,100*(1-y/x)) for x,y in zip(v[j],v[j+1])]
        t,p=zip(*savings)
        result[names[j]]=dict(saved_us=median(t),saved_percent=median(p),positive=sum(x>0 for x in t))
    result['size_difference_bytes']=4*5*26*37376
    for j in (0,1):
        d=sorted(y-x for x,y in zip(v[j],v[j+4]))
        result['size_change_'+names[j]]=dict(p10_us=d[2],median_us=median(d),p90_us=d[26])
    return result

if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
