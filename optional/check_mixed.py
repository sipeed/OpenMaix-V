"""Test mixed read and write formats with an independent BF16 conversion."""
from .graph import build
from .device_sim import plan,evaluate
from .public_cases import bf16_bits
from .fused_cases import host_float
from .nonlinear import table,apply,outside
import numpy as np

def case(n,name,target):
    x=bf16_bits(np.linspace(-7,8,n))
    b=np.linspace(-1,1,n,dtype='<f4')
    a=host_float(x)
    data=x.tobytes()+b.tobytes()
    text='input A bf16 $N\ninput B f32 $N\n'
    if name in ('silu','sigmoid'):
        raw=table(name)
        data+=raw+bytes(16)
        text+=f'input T u8 1728\n{name}.{target} H A T\n'
        h=apply(a,raw,outside(name))
    elif name=='fma':
        text+=f'fma.{target} H A B A\n'
        h=(a.astype('d')*b+a).astype('f')
    else:
        text+=f'{name}.{target} H A B\n'
        h=a+b if name=='add' else a*b
    text+='mul.bf16 Y H B\nreturn H Y'
    model=build(text,[f'N={n}'])
    if target=='bf16':
        v=bf16_bits(h)
        h=host_float(v)
    else:v=h
    want=v.tobytes()+bf16_bits(h*b).tobytes()
    y=evaluate(plan(model),data)
    if y!=want:raise ValueError('mismatch')
    return model,data,y

if __name__=='__main__':
    for n in (128,512,4096):
        for name in ('mul','add','fma','sigmoid','silu'):
            for kind in ('bf16','f32'):
                case(n,name,kind)
        print(n,'10 matches')
