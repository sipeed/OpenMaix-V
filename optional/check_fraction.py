"""Functional checks of two Q24 operations and a single row of centered softmax."""
from pathlib import Path
import numpy as np
from .fraction import table
from .graph import build
from .device_sim import plan,evaluate

def case(op,n,seed):
    rng=np.random.default_rng(seed)
    if op=='softmax':
        source=(Path(__file__).resolve().parents[1]/'examples/flow/softmax.omk').read_text()
        x=rng.uniform(-30,0,n).astype('<f4') if seed else np.zeros(n,'<f4')
        x-=x.max()
        values=np.exp(x.astype('d'))
        ref=values/values.sum()
        extra=np.r_[np.log2(np.e),[0]*8,[1]*7].astype('<f4').tobytes()
        data=x.tobytes()+extra+table('exp2')+bytes(16)
    else:
        source=f'input X f32 $N\ninput T u8 1728\n{op} Y X T\nreturn Y'
        x=(rng.uniform(-25,8,n) if seed else np.linspace(-15,8,n)).astype('<f4')
        if op=='log2':x=np.exp2(x)
        ref=(np.log2 if op=='log2' else np.exp2)(x.astype('d'))
        data=x.tobytes()+table(op)+bytes(16)
    image=build(source,[f'N={n}'])
    y=evaluate(plan(image),data)
    result=np.frombuffer(y,'<f4')
    err=abs(result-ref)
    if op=='exp2':err/=ref
    if not np.isfinite(err).all() or err.max()>2e-6:raise ValueError(op)
    if op=='softmax' and (np.min(result)<0 or abs(result.sum(dtype='d')-1)>2e-6):
        raise ValueError('normalization')
    return image,data,y,float(err.max())

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    root=parser.parse_args().out
    if root:root.mkdir()
    for kind in ('exp2','log2','softmax'):
        for n in (16,64,512,4096):
            tests=[case(kind,n,i) for i in (0,9,734)]
            print(kind,n,max(v[3] for v in tests))
            if root and n==512:
                d=root/kind
                d.mkdir()
                for key,v in zip(('model.axmodel','X.bin','want_Y.bin'),tests[1]):
                    (d/key).write_bytes(v)
