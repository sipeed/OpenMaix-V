"""Execute FP32 recurrence tests from self-generated binary files."""
from .graph import build
from .device_sim import plan,evaluate
import numpy as np

def case(op,n,t):
    source='input X f32 $N\ninput B f32 $N\n'
    x=np.arange(n,dtype='<f4')%37-18
    b=np.full(n,{'add':.25,'mul':.5,'fma':1}[op],'<f4')
    c=np.arange(n,dtype='<f4')%7
    values=[x,b]
    if op=='fma':
        source+='input C f32 $N\n'
        values.append(c)
    source+='repeat $T '+op+' Y X B'+(' C' if op=='fma' else '')+'\nreturn Y'
    model=build(source,[f'N={n}',f'T={t}'])
    data=b''.join(v.tobytes() for v in values)
    y=evaluate(plan(model),data)
    for _ in range(t):
        x=(x+b if op=='add' else x*b if op=='mul' else x*b+c)
    if x.tobytes()!=y:raise ValueError('wrong recurrence')
    return model,data,y

if __name__=='__main__':
    from pathlib import Path
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    root=p.parse_args().out
    if root:root.mkdir()
    for op in ('add','mul','fma'):
        for n in (128,4096):
            sizes=[]
            for t in (1,2,3,4,7,12,63,64):
                model,data,y=case(op,n,t)
                sizes.append(len(model))
                if root and n==128 and t in (7,12):
                    d=root/(op+str(t))
                    d.mkdir()
                    for key,v in [('model.axmodel',model),('X.bin',data),('want_Y.bin',y)]:
                        (d/key).write_bytes(v)
            print(op,n,sizes)
    for t in (0,65,-1):
        try:case('add',128,t)
        except ValueError:continue
        raise ValueError('invalid count accepted')
