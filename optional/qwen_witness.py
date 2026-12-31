"""Pack private batch results in client execution order. Keep this file local."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from .qwen_audit import PROMPT,EXPECTED

def collect(src):
    if json.loads((src/'input.json').read_text())!=PROMPT:raise ValueError('prompt')
    def tensor(name,shape):
        x=np.load(src/name,allow_pickle=False)
        if x.dtype!=np.dtype('<f4') or x.shape!=shape or not np.isfinite(x).all():
            raise ValueError(name)
        return x
    data=[]
    for i,token in enumerate(EXPECTED):
        n=1 if i else 24
        rows=np.stack([tensor(f'{i}_layer{j}.npy',(n,2560)) for j in range(36)],axis=1)
        logits=tensor(f'{i}_logits.npy',(151936,))
        if logits.argmax()!=token:raise ValueError('selection')
        data.extend([rows.tobytes(),logits.tobytes()])
    return b''.join(data)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    data=collect(a.reference)
    with a.out.open('xb') as f:f.write(data)
    a.out.chmod(0o600)
    print(len(data),hashlib.sha256(data).hexdigest())
