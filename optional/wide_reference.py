"""Independent FP64 dequantization and dense products for three published exceptions."""
import numpy as np

def dense(x,pair,kind):
    raw,q=pair
    rows=len(q)
    # Decode each nibble as a separate column, then contract pairs with the two halves of x.
    data=raw.reshape(rows,-1)
    if kind=='fp4':
        table=np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
        scale=np.ldexp(1.+(q%8)/8,(q//8)-7)
        width=8
    elif kind=='g128':
        table=np.arange(-8,8,dtype='d')
        data=data^0x88
        scale=q
        width=64
    else:raise ValueError(kind)
    y=np.zeros((len(x),rows),'d')
    for i in (0,1):
        value=table[(data>>(4*i))&15]
        weight=(value.reshape(rows,-1,width)*scale[:,:,None]).reshape(rows,-1)
        y+=x[:,i::2].astype('d')@weight.T
    return y

def report(label,out,target):
    diff=np.linalg.norm(out.astype('d')-target)/np.linalg.norm(target)
    print(label,'relative L2 vs dense FP64',float(diff),flush=True)
    if not np.isfinite(diff) or diff>=.01:
        raise ValueError('relative L2 exceeds 1%')
