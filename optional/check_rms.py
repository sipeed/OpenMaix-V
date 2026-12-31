"""Check functional RMSNorm against a direct FP64 expression."""
from pathlib import Path
import numpy as np
from .graph import build
from .device_sim import plan,evaluate

def case(n,seed):
    source=(Path(__file__).resolve().parents[1]/'examples/flow/rms.omk').read_text()
    model=build(source,[f'N={n}'])
    rng=np.random.default_rng(seed)
    x=(rng.normal(size=n) if seed else np.zeros(n)).astype('<f4')
    gain=rng.uniform(.25,2,n).astype('<f4')
    data=np.r_[x,gain,[1/n]*8,[1e-5]*8].astype('<f4').tobytes()
    y=evaluate(plan(model),data)
    z=x.astype('d')
    ref=z*gain/np.sqrt(np.mean(z*z)+1e-5)
    err=abs(np.frombuffer(y,'<f4')-ref).max()
    if not np.isfinite(err) or err>2e-6:raise ValueError('RMS mismatch')
    return model,data,y,err

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    folder=parser.parse_args().out
    if folder:folder.mkdir()
    for n in (64,128,192,256,512,1024,2048,4096):
        print(n,max(case(n,s)[-1] for s in range(3)))
        if folder and n in (64,192):
            d=folder/str(n)
            d.mkdir()
            image,x,y,_=case(n,1)
            for key,v in [('model.axmodel',image),('X.bin',x),('want_Y.bin',y)]:
                (d/key).write_bytes(v)
