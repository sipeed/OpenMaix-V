"""Subtract matched baselines before estimating time per four-head group."""
from pathlib import Path
from .burst_audit import columns
from .setup_audit import distribution,delta
import json

def summary(root):
    names='serial_1 serial_9 tiled_1 tiled_9 parallel_1 parallel_9 layer_orig layer_zb1 layer_zb2'.split()
    raw,v=columns(root/'blocks9.txt',names)
    d=dict(raw=raw)
    part=[delta(v[i+1],v[i],1/8) for i in (0,2,4)]
    for name,z in zip(('serial','tiled','parallel'),part):
        d[name+'_extra_group_us']=distribution(z)
    for name,z in zip(('serial','tiled'),part[:2]):
        d[name+'_saving_us']=distribution(delta(z,part[2]))
    d['tile_copy_us']=distribution(delta(v[2],v[0]))
    for i,j in [(6,7),(7,8),(6,8)]:
        d[names[i]+'_minus_'+names[j]]=distribution(delta(v[i],v[j]))
    return d

if __name__=='__main__':print(json.dumps(summary(Path(__file__).resolve().parents[1]/'data/timing'),indent=2))
