"""Fast batched replay, restricted to byte-identical g128 stream templates."""
from .g128_cpu import Batch
from .check_stream import model
from .device_sim import plan,parse,evaluate
from .public_cases import bf16_bits
import numpy as np

class Stream:
    def __init__(self,blob,backend):
        _,n,m,_,count=parse(blob)
        passes=n//36352
        if not (m in (256,512) and count==1 and 2<=passes<=24 and n==36352*passes
                and blob==model('g128',passes,m==256)):
            raise ValueError('expected canonical signed g128 stream')
        self.passes=passes
        self.narrow=m==256
        self.program=plan(blob)
        self.backend=backend

    def matrix(self,x,w,q):
        # The packed parameters are shared across all tokens in a batch.
        if x.shape[1]!=self.passes*512 or w.shape[0]%128:
            raise ValueError('incomplete tile')
        y=self.backend(x,w,q)
        return bf16_bits(y) if self.narrow else y

    def packet(self,raw):
        if len(raw)!=36352*self.passes:raise ValueError('packet length')
        blocks=np.frombuffer(raw,'u1').reshape(self.passes,-1)
        if blocks[:,33792:34304].any():raise ValueError('bias')
        a=blocks[:,:1024].copy().view('<u2').reshape(1,-1)
        w=blocks[:,1024:33792].reshape(self.passes,128,256).transpose(1,0,2).copy().reshape(128,-1)
        q=blocks[:,34304:].copy().view('<f4').reshape(-1,128).T.copy()
        return self.matrix(a,w,q).tobytes()

if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .check_segments import outputs
    p=argparse.ArgumentParser()
    p.add_argument('library',type=Path)
    p.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    backend=Batch(args.library,args.threads)
    for n in [2,5,8,19,24]:
        raw,_=outputs('g128',n,7651)
        for narrow in (False,True):
            runner=Stream(model('g128',n,narrow),backend)
            if runner.packet(raw)!=evaluate(runner.program,raw):raise ValueError('output mismatch')
            print(n,narrow,'identical')
    try:Stream(model('fp4',5,False),backend)
    except ValueError:pass
    else:raise ValueError('accepted FP4')
