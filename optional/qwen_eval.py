"""Short-context, batch-one Qwen3-4B evaluation for a fixed prompt, greedy decoding."""
import argparse
import json
from pathlib import Path
import numpy as np
from .qwen_source import Weights,fp32

def norm(x,gain):
    return (x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6)))*gain

def rotate(x,pos,base=1e6):
    theta=base**(-np.arange(64)/64)
    angle=pos[:,None,None]*theta
    c,s=np.cos(angle).astype('f'),np.sin(angle).astype('f')
    a,b=np.split(x,2,axis=-1)
    return np.concatenate([a*c-b*s,b*c+a*s],axis=-1)

def attention(q,k,v,pos):
    # Eight KV groups, four consecutive queries per group.
    a=q.reshape(-1,8,4,128).transpose(1,2,0,3)
    b=k.transpose(1,2,0)[:,None]
    scores=(a@b)*np.float32(1/np.sqrt(128))
    scores=np.where(np.arange(len(k))<=pos[:,None],scores,-np.inf)
    p=np.exp(scores-scores.max(-1,keepdims=True))
    p/=p.sum(-1,keepdims=True)
    return (p@v.transpose(1,0,2)[:,None]).transpose(2,0,1,3).reshape(len(q),4096)

class Dense:
    def __init__(self,w):
        self.w=w

    def __call__(self,name,x):
        raw=self.w.bits(name)
        if len(raw)<=16384:return x@fp32(raw).T
        return np.hstack([x@fp32(raw[i:i+8192]).T for i in range(0,len(raw),8192)])

class Decoder:
    def __init__(self,w,project=None):
        self.w=w
        self.project=project if project is not None else Dense(w)
        self.cache={}
        self.length=0

    @staticmethod
    def cache_length(pos):return pos[-1]+1

    normalize=staticmethod(norm)
    attend=staticmethod(attention)

    def normalized_heads(self,x,gain,pos):
        return rotate(norm(x,gain),pos,getattr(self.w,"rope_theta",1e6))

    def residual(self,a,b):
        return a+b

    def gated(self,g,u):
        return (g*np.exp(-np.logaddexp(0.,-g)))*u

    def block(self,x,i,pos):
        prefix=f'model.layers.{i}.'
        def weight(name):return self.w(prefix+name+'.weight')
        def mul(name,a):return self.project(prefix+name+'.weight',a)
        z=self.normalize(x,weight('input_layernorm'))
        def head(tag):
            a=mul('self_attn.'+tag+'_proj',z).reshape(len(x),-1,128)
            if tag=='v':return a
            return self.normalized_heads(a,weight('self_attn.'+tag+'_norm'),pos)
        q,k,v=map(head,('q','k','v'))
        if i in self.cache:
            oldk,oldv=self.cache[i]
            k=np.concatenate([oldk,k])
            v=np.concatenate([oldv,v])
        if len(k)!=self.cache_length(pos):raise ValueError('position mismatch')
        self.cache[i]=(k,v)
        x=self.residual(x,mul('self_attn.o_proj',self.attend(q,k,v,pos)))
        z=self.normalize(x,weight('post_attention_layernorm'))
        g=mul('mlp.gate_proj',z)
        gate=self.gated(g,mul('mlp.up_proj',z))
        y=self.residual(x,mul('mlp.down_proj',gate))
        if not np.isfinite(y).all():raise ValueError('nonfinite hidden state')
        return y

    def embed(self,ids):return fp32(self.w.bits("model.embed_tokens.weight")[ids])

    def run(self,ids,observe=None):
        if not ids or self.length+len(ids)>128 or any(type(i)!=int or not 0<=i<151936 for i in ids):
            raise ValueError('expected 1..128 tokens total')
        pos=np.arange(self.length,self.length+len(ids))
        x=self.embed(ids)
        for i in range(36):
            x=self.block(x,i,pos)
            if observe:observe(i,x)
        self.length+=len(ids)
        z=self.normalize(x[-1:],self.w('model.norm.weight'))
        logits=self.project('model.embed_tokens.weight',z)[0]
        if not np.isfinite(logits).all():raise ValueError('nonfinite logits')
        return logits

def run(decoder,ids,steps,out):
    if not 1<=steps<=128 or len(ids)+steps-1>128:raise ValueError('context limit')
    out.mkdir()
    (out/'input.json').write_text(json.dumps(ids))
    for t in range(steps):
        def save(i,x):np.save(out/f'{t}_layer{i}.npy',x)
        y=decoder.run(ids,save)
        np.save(out/f'{t}_logits.npy',y)
        token=int(y.argmax())
        print(t,token,'logit',float(y[token]),flush=True)
        if token in (151645,151643):break
        ids=[token]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('ids',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--steps',type=int,default=1)
    a=p.parse_args()
    run(Decoder(Weights(a.model)),json.loads(a.ids.read_text()),a.steps,a.out)
