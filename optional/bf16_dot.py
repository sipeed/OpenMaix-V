"""Candidate arithmetic model for finite, normal BF16 dot products with unit output scale.
Derived from output comparisons on our own K64 projection files. No timing claims.
"""
import numpy as np

def odd(value,exponent):
    """Round to odd at the given binary place, preserving exact inputs."""
    step=np.ldexp(1.,exponent)
    t=np.abs(value)/step
    return np.where(t==np.floor(t),value,np.sign(value)*(2*np.floor(t/2)+1)*step)

def dot(x,w):
    x,w=np.asarray(x,'d'),np.asarray(w,'d')
    if x.ndim!=1 or w.ndim!=2 or len(x)!=w.shape[1] or len(x)%16:
        raise ValueError('invalid projection')
    mant,exp=np.frexp(w)
    high=np.ldexp(np.trunc(mant*16),exp-4)
    code=exp+np.frexp(x)[1]-2
    code=np.where((w==0)|(x==0),-300,code)
    groups=code.reshape(len(w),-1,16).max(axis=2)
    place=np.repeat(groups,16,axis=1)
    a=odd(x*high,place-17)
    b=odd(x*(w-high),place-21)
    partial=(a+b).reshape(len(w),-1,16).sum(axis=2)
    total=np.zeros(len(w),'d')
    top=-300
    for e,v in zip(groups.T,partial.T):
        top=np.maximum(top,e)
        total=odd(total,top-21)+odd(v,top-21)
    return total.astype('<f4')
