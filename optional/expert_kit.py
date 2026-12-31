"""Generate a private dynamic routing kit for layer 0 of Qwen3.5-35B-A3B."""
import argparse,math
from pathlib import Path
import numpy as np
from .moe_calls import images,constants
from .moe35 import Layer,Engine,cases
from .qwen_source import digest
from .device_sim import evaluate

def reference(e,r,x):
    scores=np.cumsum(r.astype('d')*x,axis=1)[:,-1]
    ids=np.argsort(-scores[:256],kind='stable')[:8].tolist()
    prob=[math.exp(scores[i]-scores[ids[0]]) for i in ids]
    total=sum(prob)
    weights=np.array([p/total for p in prob]+[1/(1+math.exp(-scores[256]))],'<f4')
    ids.append(256)
    y=np.zeros(2048,'<f4')
    for i,w in zip(ids,weights):
        gate=e.q((i,'gate_up'),x[None,:])
        h=np.frombuffer(evaluate(e.activation,gate.tobytes()+e.lut),'<f4')
        y+=w*e.q((i,'down'),h[None,:])[0]
    if not np.isfinite(y).all():raise ValueError('nonfinite')
    return np.array(ids,'<i4').tobytes()+y.tobytes()

def generate(layer,library,dest):
    e=Engine(Layer(layer),library,4)
    dest.mkdir(mode=0o700)
    for n,models in images().items():
        for name,model in zip(('gu','act','down'),models):
            (dest/f'{name}{n}.axmodel').write_bytes(model)
    with (dest/'experts.bin').open('xb') as f:
        for i in range(257):
            for op,blocks in [('gate_up',32),('down',16)]:
                b=constants(*e.q.packed((i,op)))
                if len(b)!=blocks*37376:raise ValueError('block')
                f.write(b)
    r=np.vstack((e.w.route,e.w.shared))
    (dest/'route.f32').write_bytes(r.astype('<f4').tobytes())
    (dest/'silu.bin').write_bytes(e.lut)
    x=dict(cases())['mixed16'][:4]
    (dest/'x.f32').write_bytes(x.tobytes())
    (dest/'expected.bin').write_bytes(b''.join(reference(e,r,row) for row in x))
    (dest/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in sorted(dest.iterdir())))
    print('expert bytes',(dest/'experts.bin').stat().st_size,'reference',digest(dest/'expected.bin'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('layer','library','dest'):p.add_argument(k,type=Path)
    a=p.parse_args()
    generate(a.layer,a.library,a.dest)
