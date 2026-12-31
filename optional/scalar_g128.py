"""Scalar check using integer numerators and bit shifts for BF16 x signed 4-bit codes."""
import math
import numpy as np

def scaled(n,shift):
    if shift>=0:return n<<shift
    q,r=divmod(abs(n),1<<(-shift))
    return (-1 if n<0 else 1)*(q|bool(r))

def reference(x,pair):
    raw,scales=pair
    codes=raw.reshape(len(scales),-1)
    small=[math.frexp(float(v)) for v in x.ravel()]
    result=[]
    for row,factors in zip(codes.tolist(),scales):
        acc=np.float32(0)
        for g,scale in enumerate(factors):
            total=0
            prev=-1000
            for b in range(8):
                idx=g*128+16*b
                terms=[]
                for j in range(idx,idx+16):
                    code=row[j//2]>>(4*(j%2))&15
                    w=code if code<8 else code-16
                    frac,e=small[j]
                    if not frac or not w:continue
                    terms.append((int(frac*256)*w,e-8,e+abs(w).bit_length()-2))
                if not terms:continue
                level=max(v[2] for v in terms)
                p=sum(scaled(a,e-level+17) for a,e,_ in terms)
                top=max(prev,level)
                total=scaled(total,prev-top)+scaled(p,level+4-top)
                prev=top
            unscaled=np.float32(math.ldexp(total,prev-21))
            acc+=unscaled*np.float32(scale)
        result.append(acc)
    return np.asarray([result],'<f4')
