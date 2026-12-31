"""Independent integer-significand version of the FP4 paired-group hypothesis."""
import math
import numpy as np
from .scalar_g128 import scaled

def reference(x,pair):
    data,scales=pair
    x=[math.frexp(float(t)) for t in x.ravel()]
    twice=(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12)
    results=[]
    for codes,scale in zip(data.reshape(len(scales),-1).tolist(),scales.tolist()):
        top=-500
        total=0
        for j in range(0,len(scale),2):
            pair_values=[]
            for group in (j,j+1):
                terms=[]
                for pos in range(group*16,group*16+16):
                    m,e=x[pos]
                    w=twice[(codes[pos//2]>>(4*(pos%2)))&15]
                    if m and w:
                        terms.append((int(m*256)*w,e-9,e+max(2,abs(w).bit_length())-3,pos//2))
                if not terms:continue
                high=max(t[2] for t in terms)
                unit=min(t[1] for t in terms)
                pairs={}
                for v,shift,_,i in terms:
                    pairs[i]=pairs.get(i,0)+(v<<(shift-unit))
                part=sum(scaled(pair,unit-high+16) for pair in pairs.values())
                exponent,fraction=divmod(scale[group],8)
                if not 1<=exponent<15:raise ValueError('expected normal positive scale')
                pair_values.append((part*(8+fraction),high+exponent-7))
            if pair_values:
                peak=max(e for _,e in pair_values)
                value=sum(scaled(v,e-peak) for v,e in pair_values)
                new=max(top,peak)
                total=scaled(total,top-new)+scaled(value,peak-new)
                top=new
        results.append(math.ldexp(total,top-19))
    return np.asarray([results],'<f4')
