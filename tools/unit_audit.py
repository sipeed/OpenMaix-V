"""Reproduce short/long graph deltas in microseconds. Compare matched rounds only within a process."""
from pathlib import Path
import statistics,json
from .engine_audit import audit

ROOT=Path(__file__).resolve().parents[1]/'data/timing'

def units(root=ROOT):
    out={}
    for filename,control,ops in [('unit','add8 empty load8 nop8','add exp2 fma log2 mul prefix scale128 scale4 sigmoid silu sqrt squares sum'),('recip','','recip')]:
        names=[f'{k}_128_{r}' for k in control.split() for r in (1,65)]
        names+=sorted(f'{k}_{n}_{r}' for k in ops.split() for n in (128,512,4096) for r in (1,65))
        f=root/(filename+'.txt')
        a=audit(f,names,30)
        by={n:[] for n in names}
        for line in f.read_text().splitlines():
            w=line.split()
            if w[0]=='call' and w[2]=='timed':by[w[1]].append(float(w[-1]))
        def diff(k):return [(x-y)/64 for x,y in zip(by[k+'_65'],by[k+'_1'])]
        for name in names[::2]:
            k=name[:-2]
            b,c=a[name],a[k+'_65']
            record=dict(short=b,long=c,delta_us=(c['median_us']-b['median_us'])/64)
            if control and k!='empty_128':
                adjusted=sorted(x-y for x,y in zip(diff(k),diff('empty_128')))
                record.update(adjusted_median_us=statistics.median(adjusted),
                              p10_us=adjusted[2],p90_us=adjusted[26],positive=sum(v>0 for v in adjusted))
            out[k]=record
    return out

if __name__=='__main__':print(json.dumps(units(),indent=2))
