"""Replay compiled RMS normalization, residual, gate and per-head rotation graphs."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .qwen_eval import Decoder
from .graph import build
from .parallel_graph import build as replicate
from .device_sim import plan,evaluate
from .nonlinear import table

FLOW=Path(__file__).resolve().parents[1]/'examples/flow'

@lru_cache(None)
def graph(name,n,powers=False):
    if name=='normalize':
        src=(FLOW/'rms.omk').read_text()
    elif name=='head':
        if n!=128:raise ValueError('head dimension')
        src=(FLOW/'headrot.omk').read_text()
        if powers:
            from .table_norm import transform
            src=transform(src,'headrot')
        return plan(replicate(src,4))
    elif name=='add':
        src='input X f32 $N\ninput Y f32 $N\nadd R X Y\nreturn R'
    elif name=='gate':
        src='input X f32 $N\ninput Y f32 $N\ninput T u8 1728\nsilu S X T\nmul R S Y\nreturn R'
    else:raise ValueError(name)
    if powers and name=='normalize':
        from .table_norm import transform
        src=transform(src,'rms')
    return plan(build(src,[f'N={n}']))

@lru_cache(None)
def lut():
    return table('silu')+bytes(16)

def packet(gain):
    return gain.astype('<f4').tobytes()+np.array([1/len(gain)]*8+[1e-6]*8,'<f4').tobytes()

class GraphDecoder(Decoder):
    powers=False
    def suffix(self,name):
        if not self.powers:return b''
        from .table_norm import extra
        return extra(name)

    def normalize(self,x,gain):
        params=packet(gain)+self.suffix("rms")
        prog=graph('normalize',len(gain),self.powers)
        return np.stack([np.frombuffer(evaluate(prog,row.tobytes()+params),'<f4') for row in x])

    def normalized_heads(self,x,gain,pos):
        prog=graph('head',128,self.powers)
        theta=getattr(self.w,"rope_theta",1e6)**(-np.arange(64)/64)
        result=np.empty_like(x)
        for i,row in enumerate(x):
            angle=pos[i]*theta
            c,s=np.cos(angle),np.sin(angle)
            params=packet(gain)+np.r_[c,c,-s,s].astype('<f4').tobytes()+self.suffix('headrot')
            for h in range(0,len(row),4):
                data=b''.join(v.tobytes()+params for v in row[h:h+4])
                result[i,h:h+4]=np.frombuffer(evaluate(prog,data),'<f4').reshape(4,256)[:,128:]
        return result

    def residual(self,a,b):
        prog=graph('add',a.shape[1])
        return np.stack([np.frombuffer(evaluate(prog,u.tobytes()+v.tobytes()),'<f4') for u,v in zip(a,b)])

    def gated(self,g,u):
        y=np.empty_like(g)
        for j in range(0,g.shape[1],4096):
            n=min(4096,g.shape[1]-j)
            prog=graph('gate',n)
            for i in range(len(g)):
                raw=g[i,j:j+n].tobytes()+u[i,j:j+n].tobytes()+lut()
                y[i,j:j+n]=np.frombuffer(evaluate(prog,raw),'<f4')
        return y

@lru_cache(None)
def attention_program(name,powers=False):
    src=(FLOW/(name+'.omk')).read_text()
    if powers and name=='value128':
        from .table_norm import transform
        src=transform(src,name)
    return plan(replicate(src,4))

class AttentionDecoder(GraphDecoder):
    def attend(self,q,k,v,pos):
        from .fraction import table as fraction
        from .public_cases import bf16_bits
        if len(k)>128:raise ValueError('attention capacity')
        score=attention_program('score128')
        value=attention_program('value128',self.powers)
        power_bytes=self.suffix('value128')
        params=bytes(512)+np.ones(128,'<f4').tobytes()
        coeff=np.full(128,np.log2(np.e)/np.sqrt(128),'<f4')
        prefix=params+coeff.tobytes()
        suffix=np.array([0]+[1]*7,'<f4').tobytes()+fraction('exp2')+bytes(16)+params[512:]
        out=np.empty_like(q)
        qa,ka,va=map(bf16_bits,[q,k,v])
        for t,p in enumerate(pos):
            n=int(p)+1

            for g in range(8):
                keys=np.pad(ka[:n,g],((0,128-n),(0,0)))
                values=np.pad(va[:n,g].T,((0,0),(0,128-n)))
                tail=keys.tobytes()+prefix
                data=b''.join(qa[t,h].tobytes()+tail for h in range(g*4,g*4+4))
                logits=np.frombuffer(evaluate(score,data),'<f4').reshape(4,128)
                valid=logits[:,:n]
                centered=np.full((4,128),-100.,'<f4')
                centered[:,:n]=np.maximum(valid-valid.max(axis=1,keepdims=True),-120.)
                tail=suffix+values.tobytes()+params+power_bytes
                raw=b''.join(row.tobytes()+tail for row in centered)
                y=np.frombuffer(evaluate(value,raw),'<f4').reshape(4,2,128)
                prob=y[:,0]
                if (np.any(prob<0) or np.any(prob[:,n:]>1e-10)
                    or np.max(abs(prob.sum(1)-1))>1e-4):raise ValueError('probability')
                out[t,g*4:g*4+4]=y[:,1]
        return out.reshape(len(q),4096)
