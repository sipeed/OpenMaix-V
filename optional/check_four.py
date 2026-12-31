"""Compare packed FP4 data with an independent floating-point quantizer."""
from pathlib import Path
import argparse
import numpy as np
from .story_four import pack
from .qwen_fp4 import FP4
from .qwen_scores import CODES,SCALE
from .qwen_source import fp32
from .public_cases import bf16_bits

class Input:
    def __init__(self):
        rng=np.random.default_rng(712)
        self.w=bf16_bits(rng.normal(size=(128,2560))*.025)
        self.w[0]=0
    def bits(self,name):return self.w

def check(path):
    inp=Input()
    for mx in [False,True]:
        mode='mx' if mx else 'nv'
        q=FP4(inp,path,2,mx)
        c,s=q.packed('weight')
        if mx and (np.any(s%8) or not np.array_equal(s[:,::2],s[:,1::2])):raise ValueError('scale pair')
        values=CODES[np.stack([c&15,c>>4],axis=-1)].reshape(128,-1,16)
        actual=(values*SCALE[s][:,:,None]*(128/q.factor)).reshape(128,-1)
        ref=pack(fp32(inp.w).astype('d'),mode)[0]
        if not np.array_equal(actual,ref):raise ValueError((mode,np.count_nonzero(actual!=ref)))
        print(mode,ref.size,'values equal')
        inp.w[1,0]=0x7f80
        try:q.packed('nonfinite')
        except ValueError:pass
        else:raise ValueError('accepted infinity')
        inp.w=Input().w

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('library',type=Path)
    check(p.parse_args().library)
