"""Private RMS inputs at position zero. Do not share the generated files."""
from .qwen_source import Weights
from .qwen_ops import packet,FLOW,replicate
from .qwen_fp4 import FP4,LowDecoder
from .qwen_audit import PROMPT
from .public_cases import bf16_bits
from .element_sim import reduce4
from pathlib import Path
import numpy as np
import argparse

def generate(model,library,reference,out):
    w=Weights(model)
    out.mkdir(mode=0o700)
    graph=replicate((FLOW/'rms.omk').read_text(),1,['N=2560'])
    class Save(LowDecoder):
        count=0
        def normalize(self,x,gain):
            y=super().normalize(x,gain)
            if self.count<4:
                name=f'layer{self.count//2}_norm{self.count%2}'
                d=out/name
                d.mkdir()
                (d/'model.axmodel').write_bytes(graph)
                (d/'X.bin').write_bytes(x.tobytes()+packet(gain))
                (d/'want_Y.bin').write_bytes(y.tobytes())
                v=reduce4(x[0]*x[0])*np.float32(1/2560)+np.float32(1e-6)
                inv=np.reciprocal(np.sqrt(v))
                if ((x*inv)*gain).tobytes()!=y.tobytes():raise ValueError('RMS')
                u=int(inv.view('u4'))
                for width in (4,16,64):
                    nearby=np.arange(u-width,u+width+1,dtype='<u4').view('<f4')
                    z=(x*nearby[:,None])*gain
                    print(name,width,int((bf16_bits(y)!=bf16_bits(z)).any(0).sum()))
            self.count+=1
            return y
    e=Save(w,FP4(w,library,4))
    x=e.embed(PROMPT[:1])
    for i in range(2):
        x=e.block(x,i,np.array([0]))
        expect=np.load(reference/f'0_layer{i}.npy',allow_pickle=False)
        if x.tobytes()!=expect[0].tobytes():raise ValueError(i)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','library','reference','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    generate(a.model,a.library,a.reference,a.out)
