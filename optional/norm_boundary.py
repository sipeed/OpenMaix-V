"""Test sensitivity at a real normalization boundary, with no board data."""
import argparse,json
from pathlib import Path
import numpy as np
from .qwen_source import Weights
from .qwen_fp4 import FP4,LowDecoder
from .qwen_audit import PROMPT
from .public_cases import bf16_bits
from .element_sim import reduce4

def analyze(model,library,reference):
    w=Weights(model)
    class Inspect(LowDecoder):
        index=0
        def normalize(self,x,gain):
            a=super().normalize(x,gain)
            if self.index==3:
                self.row=x
                self.gain=gain
                self.baseline=a
            self.index+=1
            return a
    e=Inspect(w,FP4(w,library,4))
    x=e.embed(PROMPT[:1])
    for i in range(2):
        x=e.block(x,i,np.array([0]))
        want=np.load(reference/f'0_layer{i}.npy',allow_pickle=False)
        if x.tobytes()!=want[0].tobytes():raise ValueError('layer reference')
    v=reduce4(e.row[0]*e.row[0])*np.float32(1/2560)+np.float32(1e-6)
    inv=np.reciprocal(np.sqrt(v))
    if ((e.row*inv)*e.gain).tobytes()!=e.baseline.tobytes():raise ValueError('baseline')
    def mul(name,z):return e.project('model.layers.1.mlp.'+name+'_proj.weight',z)
    outputs={}
    records=[]
    for steps in range(-16,17):
        scale=np.array(int(inv.view('u4'))+steps,dtype='<u4').view('<f4')
        z=(e.row*scale)*e.gain
        key=bf16_bits(z).tobytes()
        if key not in outputs:
            h=e.gated(mul('gate',z),mul('up',z))
            outputs[key]=e.residual(e.row,mul('down',h))
        y=outputs[key]
        different=np.flatnonzero(y.view('<u4')!=x.view('<u4'))
        delta=y.astype('d')-x
        records.append(dict(steps=steps,changed_channels=np.flatnonzero(bf16_bits(e.baseline)!=bf16_bits(z)).tolist(),
            count=int(len(different)),first=int(different[0]) if len(different) else None,
            relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(x.astype('d'))),
            max_abs=float(np.max(np.abs(delta)))))
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','library','reference','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    report=analyze(a.model,a.library,a.reference)
    with a.out.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
