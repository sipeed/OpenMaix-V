"""Recompute the 1025-repeat controls and the bounded, same-address transfer sweep."""
from .engine_audit import audit
from .unit_audit import ROOT
import statistics,json

def records(root=ROOT):
    controls='empty nop add barrier branch dual independent jump load local store taken'.split()
    keys=[k+'_512' for k in controls]+['read_'+str(n) for n in [32,512,16384,65536,98304]]
    names=[k+'_'+str(n) for k in keys for n in (1,65 if k.startswith('read') else 1025)]
    f=root/'ctrl.txt'
    raw=audit(f,names,30)
    by={n:[] for n in names}
    for line in f.read_text().splitlines():
        w=line.split()
        if w[0]=='call' and w[2]=='timed':by[w[1]].append(float(w[-1]))
    results={}
    def dif(k):
        n=64 if k.startswith('read') else 1024
        return [(b-a)/n for a,b in zip(by[k+'_1'],by[k+'_'+str(n+1)])]
    for k in keys:
        v=dif(k)
        op=k.split('_')[0]
        med=statistics.median(v)
        d=results[k]=dict(short=raw[k+'_1'],long=raw[k+('_65' if op=='read' else '_1025')],paired_us=med)
        if op=='read':
            d['logical_GB_s']=int(k.split('_')[1])/med/1000 if med>0 else None
        elif op!='empty':
            ref='dual' if op in ('barrier','local') else 'nop' if op in ('branch','taken','jump') else 'empty'
            count=1 if op=='dual' else 8
            t=sorted((x-y)*1000/count for x,y in zip(v,dif(ref+'_512')))
            d.update(control=ref,increment_ns=statistics.median(t),p10_ns=t[2],p90_ns=t[26],positive=sum(x>0 for x in t))
    return results

if __name__=='__main__':print(json.dumps(records(),indent=2))
