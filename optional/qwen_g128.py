"""Single-copy symmetric signed W4 with one FP32 scale per 128 weights."""
import argparse,ctypes as ct,json
from pathlib import Path
import numpy as np
from .qwen_source import Weights
from .qwen_eval import run
from .qwen_ops import AttentionDecoder
from .stream_cpu import Stream,Batch,model,bf16_bits

class Q4:
    def __init__(self,w,library,threads):
        self.w=w
        self.data={}
        backend=Batch(library,threads)
        self.runner={k:Stream(model('g128',k//512,False),backend) for k in (2560,4096,9728)}
        self.threads=threads
        self.op=ct.CDLL(str(library.resolve(strict=True))).quant_rows
        self.op.restype=ct.c_int
        self.op.argtypes=[ct.c_int]*2+[np.ctypeslib.ndpointer(dtype=t,ndim=2,flags='C_CONTIGUOUS,ALIGNED') for t in ('<u2','u1','<f4')]
    def packed(self,name):
        if name not in self.data:
            a=self.w.bits(name)
            n,k=a.shape
            if k not in self.runner or n%128 or not 128<=n<=262144:raise ValueError('matrix dimensions')
            c=np.empty((n,k//2),'u1')
            s=np.zeros((n,k//128),'<f4')
            if self.op(a.size//128,self.threads,a,c,s) or not (np.isfinite(s)&(s>0)).all():raise ValueError('quantization failed')
            self.data[name]=c,s
        return self.data[name]
    def __call__(self,name,x):
        v=bf16_bits(x.copy(order='C'))
        return self.runner[v.shape[1]].matrix(v,*self.packed(name))

class LowDecoder(AttentionDecoder):
    def embed(self,ids):
        c,s=self.project.packed('model.embed_tokens.weight')
        u=c[ids]
        z=np.stack([u&15,u>>4],axis=2).reshape(len(ids),-1).astype('i2')
        return (((z+8)%16-8).astype('f')*np.repeat(s[ids],128,axis=1))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','ids','out','library'):p.add_argument(name,type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--steps',type=int,default=1)
    a=p.parse_args()
    w=Weights(a.model)
    q=Q4(w,a.library,a.threads)
    run(LowDecoder(w,q),json.loads(a.ids.read_text()),a.steps,a.out)
    print(len(q.data),sum(c.nbytes+s.nbytes for c,s in q.data.values()))
