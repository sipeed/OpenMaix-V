"""Synthetic checks for the short reference decoder and compiled arithmetic."""
import numpy as np
from .qwen_eval import Decoder,attention
from .qwen_ops import AttentionDecoder

def check():
    rng=np.random.default_rng(701)
    ref=Decoder(None)
    sim=AttentionDecoder(None)
    def sample(*s):return rng.normal(size=s).astype('f')
    def verify(a,b,tol):
        if not np.isfinite(b).all() or np.max(abs(a-b))>tol:raise ValueError('op mismatch')
    pos=np.arange(5)
    q,k,v=sample(5,32,128),sample(5,8,128),sample(5,8,128)
    gain=sample(128)
    for x in (q,k):
        verify(ref.normalized_heads(x,gain,pos),sim.normalized_heads(x,gain,pos),3e-6)
    x,y=sample(5,2560),sample(5,2560)
    gain=sample(2560)
    verify(ref.normalize(x,gain),sim.normalize(x,gain),4e-6)
    verify(ref.residual(x,y),sim.residual(x,y),0)
    g,u=sample(5,9728),sample(5,9728)
    verify(ref.gated(g,u),sim.gated(g,u),.0003)
    full=attention(q,k,v,pos)
    streamed=np.vstack([attention(q[i:i+1],k[:i+1],v[:i+1],pos[i:i+1]) for i in pos])
    verify(full,streamed,3e-6)
    got=sim.attend(q,k,v,pos)
    verify(full,got,.04)
    last=sim.attend(q[-1:],k,v,pos[-1:])
    verify(got[-1:],last,0)
    print('short attention max difference',np.max(abs(full-got)))

if __name__=='__main__':check()
