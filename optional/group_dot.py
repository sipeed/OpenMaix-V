"""Candidate single-pass G128 arithmetic for 128..512 input channels."""
import numpy as np
from .bf16_dot import odd

def dot(x,weights,scales,initial=None):
    x=x.astype('d')
    exp=np.frexp(x)[1]+np.frexp(weights)[1]-2
    exp=np.where((x==0)|(weights==0),-300,exp)
    shape=(len(weights),-1,8,16)
    level=exp.reshape(shape).max(3)
    products=(x*weights).reshape(shape)
    terms=odd(products,level[...,None]-17).sum(3)
    prev=0
    top=-300
    for j in range(8):
        top=np.maximum(top,level[:,:,j])
        prev=odd(prev,top-21)+odd(terms[:,:,j],top-21)
    # Round each unscaled group sum first, including halfway cases.
    terms=prev.astype('<f4')*np.asarray(scales,dtype='<f4')
    if initial is not None:
        terms[:,0]+=initial
    return np.cumsum(terms,axis=1)[:,-1]
