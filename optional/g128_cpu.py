"""Optional C++ host accelerator for the decoded signed g128 matrix operation."""
import ctypes as ct
from pathlib import Path
import numpy as np

class Batch:
    def __init__(self,library,threads=1):
        if type(threads)!=int or not 1<=threads<=64:raise ValueError('threads')
        self.threads=threads
        self.op=ct.CDLL(str(Path(library).resolve(strict=True))).g128_batch
        self.op.restype=ct.c_int
        self.op.argtypes=[ct.c_int]*4+[np.ctypeslib.ndpointer(dtype=t,ndim=2,flags='C_CONTIGUOUS,ALIGNED')
                                     for t in ['<u2','u1','<f4','<f4']]

    def __call__(self,x,w,scales):
        if x.ndim!=2 or w.ndim!=2:raise ValueError('matrix rank')
        b,k=x.shape
        n=w.shape[0]
        if not (1<=b<=256 and 1<=n<=262144 and 1024<=k<=12288 and k%512==0
                and w.shape==(n,k//2) and scales.shape==(n,k//128)):
            raise ValueError('shape')
        if not np.isfinite(scales).all():raise ValueError('nonfinite scale')
        y=np.empty((b,n),'<f4')
        status=self.op(b,n,k,self.threads,x,w,scales,y)
        if status or not np.isfinite(y).all():raise ValueError(f'host arithmetic status {status}')
        return y

if __name__=='__main__':
    import argparse,time
    from .check_segments import outputs
    from .check_stream import model
    from .device_sim import evaluate,plan
    from .public_cases import bf16_bits
    p=argparse.ArgumentParser()
    p.add_argument('library',type=Path)
    p.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    op=Batch(args.library,args.threads)
    for passes in [2,5,8,19,24]:
        x,ref=outputs('g128',passes,891)
        blocks=np.frombuffer(x,'u1').reshape(passes,-1)
        a=blocks[:,:1024].copy().view('<u2').reshape(1,-1)
        w=blocks[:,1024:33792].reshape(passes,128,256).transpose(1,0,2).copy().reshape(128,-1)
        q=blocks[:,34304:].copy().view('<f4').reshape(-1,128).T.copy()
        exe=plan(model('g128',passes,False))
        rng=np.random.default_rng(passes)
        v=rng.normal(size=(5,512*passes))*np.exp2(rng.integers(-80,80,(5,512*passes)))
        aa=np.vstack([a,bf16_bits(v),np.zeros_like(a)])
        y=op(aa,w,q)
        for row,r in zip(aa,y):
            data=blocks.copy()
            data[:,:1024]=row.view('u1').reshape(passes,-1)
            if evaluate(exe,data.tobytes())!=r.tobytes():raise ValueError('device arithmetic mismatch')
        np.testing.assert_array_equal(y[0],ref.reshape(-1))
        print(passes,y.size,'match')
    for rows,k in [(6144,2560),(2560,9728)]:
        x=bf16_bits(rng.normal(size=(1,k)))
        w=rng.integers(0,256,(rows,k//2),dtype='u1')
        q=rng.random((rows,k//128),dtype='f')
        op(x,w,q)
        durations=[]
        for _ in range(5):
            start=time.perf_counter()
            y=op(x,w,q)
            durations.append(time.perf_counter()-start)
        print(rows,k,'host median ms',round(np.median(durations)*1000,2))
