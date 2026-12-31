"""FP4 E2M1 weight experiment with one normal E4M3FN scale per 16 values."""
import argparse,ctypes as ct,json
from pathlib import Path
import numpy as np
from .qwen_source import Weights
from .qwen_eval import run
from .qwen_ops import AttentionDecoder
from .stream_cpu import model,bf16_bits,plan
from .device_sim import evaluate
from .check_segments import outputs
from tools.weight_lut import decode,E2M1

class FP4:
    def __init__(self,w,library,threads,mx=False):
        self.w=w
        self.data={}
        if not 1<=threads<=64:raise ValueError('threads')
        self.threads=threads
        obj=ct.CDLL(str(library.resolve(strict=True)))
        self.op=obj.mx4_quant if mx else obj.fp4_quant
        self.mx=mx
        self.factor=256 if mx else 128
        self.mul=obj.fp4_run
        for func,n,types in [(self.op,2,('<u2','u1','u1')),(self.mul,4,('<u2','u1','u1','<f4'))]:
            func.restype=ct.c_int
            func.argtypes=[ct.c_int]*n+[np.ctypeslib.ndpointer(dtype=t,ndim=2,flags='C_CONTIGUOUS,ALIGNED') for t in types]
        self.graphs={k:plan(model('fp4',k//512,False)) for k in (2560,4096,9728)}
    def packed(self,name):
        if name not in self.data:
            a=self.w.bits(name)
            n,k=a.shape
            if k not in self.graphs or n%128 or not 128<=n<=262144:raise ValueError('matrix dimensions')
            c=np.empty((n,k//2),'u1')
            s=np.zeros((n,k//16),'u1')
            if self.op(a.size//16,self.threads,a,c,s) or s.min()<8 or s.max()>119:raise ValueError((name,"quantization",int(np.count_nonzero(s<8))))
            self.data[name]=c,s
        return self.data[name]
    def matrix(self,x,c,s):
        b,k=x.shape
        n=c.shape[0]
        if c.shape!=(n,k//2) or s.shape!=(n,k//16) or not n or s.min()<8 or s.max()>119:raise ValueError('shape')
        out=np.empty((b,n),'<f4')
        if self.mul(b,n,k,self.threads,x,c,s,out) or not np.isfinite(out).all():raise ValueError('product')
        return out
    def __call__(self,name,x):
        return self.matrix(bf16_bits(x.copy(order='C')),*self.packed(name))/self.factor

class LowDecoder(AttentionDecoder):
    def embed(self,ids):
        c,s=self.project.packed('model.embed_tokens.weight')
        u=c[ids]
        z=np.stack([u&15,u>>4],axis=2).reshape(len(ids),-1)
        scales=np.array([decode(i) for i in range(120)],'<f4')[s[ids]]
        return np.array([decode(i) for i in E2M1],'<f4')[z]*np.repeat(scales,16,axis=1)/self.project.factor

def check(op):
    for passes in (2,5,8,19,24):
        raw,_=outputs('fp4',passes,801)
        d=np.frombuffer(raw,'u1').reshape(passes,-1)
        a=d[:,:1024].copy().view('<u2').reshape(1,-1)
        c=d[:,1024:33792].reshape(passes,128,256).transpose(1,0,2).copy().reshape(128,-1)
        s=d[:,34304:].reshape(-1,128,2).transpose(1,0,2).copy().reshape(128,-1)
        prog=plan(model('fp4',passes,False))
        rng=np.random.default_rng(passes)
        x=rng.normal(size=(5,512*passes))*np.exp2(rng.integers(-70,70,(5,512*passes)))
        v=np.vstack([a,bf16_bits(x),np.zeros_like(a)])
        for row,y in zip(v,op.matrix(v,c,s)):
            packet=d.copy()
            packet[:,:1024]=row.view('u1').reshape(passes,-1)
            if y.tobytes()!=evaluate(prog,packet.tobytes()):raise ValueError('different output')
        print('checked',passes,len(v)*128,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','ids','out','library'):p.add_argument(name,type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--steps',type=int,default=1)
    p.add_argument("--mx",action="store_true")
    a=p.parse_args()
    w=Weights(a.model)
    q=FP4(w,a.library,a.threads,a.mx)
    check(q)
    run(LowDecoder(w,q),json.loads(a.ids.read_text()),a.steps,a.out)
    print(len(q.data),sum(c.nbytes+s.nbytes for c,s in q.data.values()))
