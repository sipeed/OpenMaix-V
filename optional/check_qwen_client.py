"""Compare the two-position layer example or complete free-run files bit for bit."""
import argparse
from pathlib import Path
import numpy as np
from .qwen_audit import PROMPT,EXPECTED
import json

def check(base,trial,mode):
    if json.loads((base/'input.json').read_text())!=PROMPT:raise ValueError('prompt')
    depth=0 if mode=='layer2' else 35
    count=2 if depth==0 else 31
    if set(trial.glob('*.f32'))!={trial/f'{i}.f32' for i in range(count)}:raise ValueError('unexpected files')
    pre=np.load(base/f'0_layer{depth}.npy',allow_pickle=False)
    if pre.shape!=(24,2560):raise ValueError('prompt states')
    terms=0
    for pos in range(count):
        if pos<23:
            expected=pre[pos]
        else:
            expected=np.load(base/f'{pos-23}_logits.npy',allow_pickle=False)
            if expected.shape!=(151936,) or int(expected.argmax())!=EXPECTED[pos-23]:raise ValueError('choice')
        if expected.dtype!=np.dtype('<f4') or not np.isfinite(expected).all():raise ValueError('reference')
        if (trial/f'{pos}.f32').read_bytes()!=expected.tobytes():raise ValueError(f'different position {pos}')
        terms+=expected.size
    print(count,'positions',terms,'identical FP32 values')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('trial',type=Path)
    p.add_argument('mode',choices=['layer2','full'])
    a=p.parse_args()
    check(a.base,a.trial,a.mode)
