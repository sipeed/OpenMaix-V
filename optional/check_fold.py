"""Artificial FP32 controls for reduction lengths and lane order."""
from pathlib import Path
import numpy as np
from .graph import build
from .device_sim import plan,evaluate

groups={'beat':(64,)*8,'short':(8,16,24,32,64,192),'long':(128,512,1024,2560,4096)}
def case(name,seed):
    rng=np.random.default_rng(seed)
    lengths=groups[name]
    lines=[f'input X{i} f32 {n}' for i,n in enumerate(lengths)]
    outputs=[]
    data=b''
    for i,n in enumerate(lengths):
        v=rng.standard_normal(n)*np.exp2(rng.integers(-3,4,n))
        data+=v.astype('<f4').tobytes()
        for op in (['rowsum'] if name=='beat' else ['sum','squares']):
            out=f'Y{len(outputs)}'
            outputs.append(out)
            lines.append(f'{op} {out} X{i}')
    lines.append('return '+' '.join(outputs))
    model=build('\n'.join(lines))
    y=evaluate(plan(model),data)
    return model,data,y
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.out:args.out.mkdir()
    for name in groups:
        for seed in [473,679,801]:
            model,x,y=case(name,seed)
            print(name,seed,len(model),len(x),len(y))
            if args.out:
                folder=args.out/f'{name}{seed}'
                folder.mkdir()
                for key,v in [('model.axmodel',model),('X.bin',x),('want_Y.bin',y)]:
                    (folder/key).write_bytes(v)
