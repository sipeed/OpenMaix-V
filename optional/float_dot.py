"""FP4 paired-scale candidate from numerical comparisons of finite one-row projections."""
import numpy as np
from .bf16_dot import odd

def dot(x,weights,scales):
    x=x.astype('d')
    exp=np.frexp(x)[1]+np.frexp(weights)[1]-2+(np.abs(weights)==.5)
    product=x*weights
    exp=np.where(product==0,-300,exp)
    level=exp.reshape(len(weights),-1,16).max(2)
    groups=odd(product.reshape(len(weights),-1,8,2).sum(3),level[:,:,None]-16).sum(2)
    scaled=groups*scales
    power=level+np.frexp(scales)[1]-1
    peak=power.reshape(len(weights),-1,2).max(2)
    pair=odd(scaled.reshape(len(weights),-1,2),peak[:,:,None]-19).sum(2)
    running=-600
    result=0
    for values,e in zip(pair.T,peak.T):
        running=np.maximum(running,e)
        result=odd(result,running-19)+odd(values,running-19)
    return result.astype('<f4')
