"""Check the direction of attention and isolate packed prompts from one another."""
import numpy as np
from .qwen_scores import Multi
from .qwen_eval import attention

def check():
    rng=np.random.default_rng(194)
    dec=Multi(None)
    dec.spans=[(0,5),(5,13),(13,16)]
    lengths=[5,8,3]
    pos=np.concatenate([np.arange(n) for n in lengths])
    q,k,v=[rng.standard_normal((16,h,128)).astype('f') for h in (32,8,8)]
    a=dec.attend(q,k,v,pos)
    for lo,hi in dec.spans:
        for i in range(lo,hi):
            b=attention(q[i:i+1],k[lo:i+1],v[lo:i+1],pos[i:i+1])
            np.testing.assert_allclose(a[i],b[0],atol=2e-6,rtol=2e-6)
    for u in (q,k,v):u[:5]*=-10
    b=dec.attend(q,k,v,pos)
    if a[5:].tobytes()!=b[5:].tobytes():raise ValueError('cross-prompt attention')
    print('16 causal positions, three isolated histories')

if __name__=='__main__':check()
