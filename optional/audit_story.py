"""Compare an eight-step trace with original FP32 decode tensors and an optional simulator trace."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def trace(path):
    if path.stat().st_size!=26624:
        raise ValueError('expected eight full steps')
    data=np.fromfile(path,'<f4').reshape(8,832).astype('d')
    if not np.isfinite(data).all():
        raise ValueError('nonfinite trace')
    return data

def summary(data,ref):
    if ref.shape!=data.shape or not np.isfinite(ref).all():
        raise ValueError('invalid reference')
    delta=np.abs(data-ref)
    a,b=data[:,320:],ref[:,320:]
    mag=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    if np.any(mag==0):
        raise ValueError('zero logits')
    cos=(a*b).sum(axis=1)/mag
    return dict(max_kv=float(delta[:,:320].max()),max_logits=float(delta[:,320:].max()),
                min_cosine=float(cos.min()),by_step=[dict(kv=float(r[:320].max()),
                logits=float(r[320:].max()),cosine=float(c)) for r,c in zip(delta,cos)],
                different=int(np.count_nonzero(delta)),first=np.argwhere(delta!=0)[:1].tolist())

def compare(path,folder,sim=None):
    rows=trace(path)
    names=[f'{kind}{i}' for i in range(5) for kind in ('key','value')]+['logits']
    targets=[403,407,261,378,432,383,286,261]
    ref=[]
    for i in range(8):
        tensors=[np.fromfile(folder/f'{i}_out_{name}.f32le','<f4') for name in names]
        if list(map(len,tensors))!=[32]*10+[512]:
            raise ValueError('invalid tensor sizes')
        ref.append(np.concatenate(tensors))
    ref=np.array(ref,'d')
    if ref[:,320:].argmax(1).tolist()!=targets:
        raise ValueError('unexpected reference tokens')
    score=summary(rows,ref)
    ids=rows[:,320:].argmax(1).tolist()
    ok=ids==targets and score['max_kv']<=.1 and score['max_logits']<=.2 and score['min_cosine']>=.9999
    result=dict(trace_md5=hashlib.md5(path.read_bytes()).hexdigest(),ids=ids,fp32=score,ok=ok)
    if sim is not None:result['sim']=summary(rows,trace(sim))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trace',type=Path)
    p.add_argument('decode',type=Path)
    p.add_argument('--sim',type=Path)
    a=p.parse_args()
    result=compare(a.trace,a.decode,a.sim)
    print(json.dumps(result,indent=2))
    raise SystemExit(int(not result['ok']))
