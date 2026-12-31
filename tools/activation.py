"""Registers for an externally supplied 1712-byte table, padded to 54 beats."""
import math
import struct
from .projection import local,words,block

def outside(kind):
    if kind in ('exp2','log2'):
        return (0,0,-math.inf,0,math.inf,0)
    if kind not in ('silu','sigmoid'):
        raise ValueError('unknown function')
    def endpoint(x):
        f=(x if kind=='silu' else 1)/(1+math.exp(-x))
        return round(f*(1<<19))/(1<<19)
    lo,hi=-10.,10.-2**-16
    return (0,int(kind=='silu'),lo,endpoint(lo),hi,endpoint(hi))

def fn(kind,n,src,coeff,dst,source='f32',target='f32'):
    ns=n*(2 if source=='bf16' else 4)
    nt=n*(2 if target=='bf16' else 4)
    base=dict.fromkeys([*range(8,17),*range(33,41),*range(52,57),74,42],0)
    base.update({2:36,3:53,31:2<<26,32:1711,41:0x4400,1:0,0:1})
    use={43:0x3b00,44:0xed13}
    for j,value in enumerate(struct.unpack('<6I',struct.pack('<6f',*outside(kind)))):
        use[45+j]=int(value)
    use.update({2:292,3:ns//32-1,6:nt//32-1,31:(5 if source=="bf16" else 7)<<26,32:n-1,37:(5 if target=="bf16" else 7)<<26,38:n-1,41:0x4040,0:1})
    if kind in ('exp2','log2'):
        use.update({41:0x41c0 if kind=='exp2' else 0x4240,43:0x800,44:0x18 if kind=='exp2' else 0xe800})
    wait=['WAIT disable=0']
    return {0:words(local(coeff,1728)+local(src,ns)),
            3:words(block(base)+wait+block(use)+wait),
            4:words(local(dst,nt))}

