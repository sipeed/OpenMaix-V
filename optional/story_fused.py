"""Generate five fused graphs with the same count of client calls as the grouped baseline."""
from pathlib import Path
import hashlib
import numpy as np
from .graph import build
from .nonlinear import table
from .story_device import build as original

def source(name):
    if name in ('out','down'):
        k=64 if name=='out' else 192
        return f"""input X bf16 {k}
input S f32 64
input W bf16 {128*k}
input P f32 256
project H X W P
view Half 0 64 H
add Y S Half
return Y
"""
    count={'qkv':1,'gate':3,'head':4}[name]
    prefix='''input X f32 64
input Gain f32 64
input Factor f32 8
input Epsilon f32 8
'''
    if name=='gate':prefix+='input T u8 1728\n'
    for j in range(count):
        prefix+=f'input W{j} bf16 8192\ninput P{j} f32 256\n'
    prefix+='''squares S X
fma Variance S Factor Epsilon
sqrt Root Variance
recip Inverse Root
scale Normal X Inverse
mul.bf16 A Normal Gain
'''
    for j in range(count):
        prefix+=f'project H{j} A W{j} P{j}\n'
    if name=='gate':
        return prefix+'''view Gate 0 192 H0 H1 H2
view Up 192 192 H0 H1 H2
silu V Gate T
mul Y V Up
return Y
'''
    return prefix+'return '+' '.join(f'H{j}' for j in range(count))+'\n'

NAMES=('qkv','out','gate','down','head')
def pack(path):
    data=bytearray(original(path)['weights.bin'])
    # Insert twenty padded rows between Gate and Up. All scale vectors here are unit.
    stride=17408
    for layer in range(5):
        start=(512+11)*64*4+layer*(5*stride+50176)+2*stride
        a=np.concatenate([np.frombuffer(data,'<u2',8192,start+j*stride).reshape(128,64) for j in range(3)])
        padded=np.zeros_like(a)
        padded[:172]=a[:172]
        padded[192:364]=a[172:344]
        for j in range(3):
            offset=start+j*stride
            data[offset:offset+16384]=padded[128*j:128*(j+1)].tobytes()
    return bytes(data)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    files={'fused.bin':pack(args.model),'silu.bin':table('silu')+bytes(16)}
    for name in NAMES:
        text=source(name)
        files[name+'.omk']=text.encode()
        files[name+'.axmodel']=build(text)
    args.out.mkdir()
    for key,data in files.items():
        print(hashlib.md5(data).hexdigest(),len(data),key)
        (args.out/key).write_bytes(data)
