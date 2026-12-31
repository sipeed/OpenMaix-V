"""Compare two-pass files with per-format references."""
from .device_sim import plan,evaluate
from .link_rows import container
from .low_precision import case as single
from tools.two_pass import compile_pair
from pathlib import Path
import numpy as np

def test(kind,seed):
    mode=kind
    lanes,part,n,m=compile_pair(kind)
    image=container([lanes],[1,n//4],[1,m//4],part)
    a,b=[single(mode,512,seed+j) for j in range(2)]
    raw=a[1]+b[1]
    y=evaluate(plan(image),raw)
    if kind=='g128':
        from .scalar_g128 import reference
        from .fused_cases import host_float
        acts=[]
        weights=[]
        scales=[]
        for data in (a[1],b[1]):
            acts.append(host_float(np.frombuffer(data[:1024],'<u2')))
            weights.append(np.frombuffer(data[1024:33792],'u1').reshape(128,-1))
            scales.append(np.frombuffer(data[34304:],'<f4').reshape(4,128).T)
        expected=reference(np.concatenate(acts),(np.hstack(weights),np.hstack(scales)))
    else:
        expected=np.frombuffer(a[2],'<f4')+np.frombuffer(b[2],'<f4')
    if y!=expected.tobytes():raise ValueError('two-pass mismatch')
    return image,raw,y

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    root=p.parse_args().out
    if root:root.mkdir()
    for kind in ['g128','fp4']:
        for seed in (0,123,991):
            image,x,y=test(kind,seed)
            print(kind,seed,len(image),len(x),len(y))
            if root and seed==0:
                folder=root/kind
                folder.mkdir()
                for key,v in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                    (folder/key).write_bytes(v)
