"""Compare schedules using matched two-layer minus one-layer timings."""
from pathlib import Path
from .burst_audit import columns
from .setup_audit import distribution,delta
import json

def pair(root,file,a,b):
    names=[x+'_'+str(n) for x in (a,b) for n in (1,2)]
    raw,v=columns(root/file,names)
    u=delta(v[1],v[0])
    w=delta(v[3],v[2])
    return dict(raw=raw,base=distribution(u),variant=distribution(w),
                saved=distribution(delta(u,w)),one=distribution(delta(v[0],v[2])),
                two=distribution(delta(v[1],v[3])))

def summary(root):
    return dict(shift=pair(root,'shift4.txt','full','s'),
                reuse=pair(root,'calc4.txt','c0','c2'))
if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
