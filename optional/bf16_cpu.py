"""Specialized arithmetic replay for one repeated BF16 matrix graph."""
import ctypes as ct
from pathlib import Path
import numpy as np
from .device_sim import plan,evaluate
from .parallel_graph import build
from .public_cases import bf16_bits

SOURCE="""input X bf16 256
input W bf16 32768
input Params f32 256
input Previous f32 128
project Partial X W Params
add Y Previous Partial
return Y"""

def image(cores=1):
    return build(SOURCE,cores)

class Batch:
    def __init__(self,library,threads=1,blob=None):
        if type(threads)!=int or not 1<=threads<=64:raise ValueError('threads')
        expected=image()
        if blob is not None and blob!=expected:raise ValueError('unsupported projection')
        self.program=plan(expected)
        self.threads=threads
        self.op=ct.CDLL(str(Path(library).resolve(strict=True))).bf16_batch
        self.op.restype=ct.c_int
        self.op.argtypes=[ct.c_int]*4+[np.ctypeslib.ndpointer(dtype=t,ndim=2,flags='C_CONTIGUOUS,ALIGNED')
                                      for t in ['<u2','<u2','<f4']]
    def __call__(self,x,w):
        b,k=x.shape
        n=w.shape[0]
        if not (1<=b<=128 and 128<=n<=151936 and n%128==0 and k%256==0 and 256<=k<=12288
                and w.shape==(n,k) and x.dtype==w.dtype==np.dtype('<u2')):
            raise ValueError('shape or precision')
        for start in range(0,n,2048):
            a=w[start:start+2048]&32767
            if np.any(a>=32640) or np.any((a>0)&(a<128)):raise ValueError('non-normal weight')
        y=np.empty((b,n),'<f4')
        status=self.op(b,n,k,self.threads,x,w,y)
        if status or not np.isfinite(y).all():raise ValueError(f'host arithmetic status {status}')
        return y

def raw(x,w,prev):
    return x.tobytes()+w.tobytes()+bytes(512)+np.ones(128,'<f4').tobytes()+prev.tobytes()

def replay(exe,x,w,cores):
    accum=np.zeros(128*cores,'<f4')
    for j in range(0,len(x),256):
        packet=b''.join(raw(x[j:j+256],w[i:i+128,j:j+256],accum[i:i+128]) for i in range(0,len(w),128))
        accum=np.frombuffer(evaluate(exe,packet),'<f4')
    return accum

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('library',type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.out:args.out.mkdir()
    rng=np.random.default_rng(943)
    op=Batch(args.library,args.threads)
    for cores in (1,2,4):
        blob=image(cores)
        exe=plan(blob)
        for k in (256,2560,4096,9728):
            x=bf16_bits(rng.standard_normal((2,k))*np.exp2(rng.integers(-24,25,(2,k))))
            w=bf16_bits(rng.normal(0,.02,(128*cores,k)))
            w[0,:]=0
            x[0,::7]=0
            y=op(x,w)
            for wanted,v in zip(y,x):
                np.testing.assert_array_equal(wanted,replay(exe,v,w,cores))
            print(cores,k,y.size,'match',flush=True)
            if args.out and k==256:
                d=args.out/str(cores)
                d.mkdir()
                packet=b''.join(raw(x[0],w[i:i+128],np.zeros(128,'<f4')) for i in range(0,len(w),128))
                for name,data in [('model.axmodel',blob),('X.bin',packet),('want_Y.bin',y[0].tobytes())]:
                    (d/name).write_bytes(data)
