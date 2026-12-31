"""Compare complete layer states and free-running logits for the short 4B example."""
from pathlib import Path
import argparse
import json
import numpy as np

PROMPT=[151644,872,198,3838,374,279,6722,315,9625,30,21806,304,825,11652,13,
        151645,198,151644,77091,198,151667,271,151668,271]
EXPECTED=[785,6722,315,9625,374,12095,13,151645]

def diff(x,y):
    a=x.astype('d')
    b=y.astype('d')
    mag=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    if np.any(mag<=0):raise ValueError('zero vector')
    cos=np.sum(a*b,axis=-1)/mag
    return dict(max_abs=float(abs(a-b).max()),min_cosine=float(np.min(cos)),
                relative_l2=float(np.linalg.norm(a-b)/np.linalg.norm(a)))

def inspect(base,trial):
    for d in [base,trial]:
        if json.loads((d/'input.json').read_text())!=PROMPT:raise ValueError('different prompt')
    rows=[]
    for step,expected in enumerate(EXPECTED):
        def pair(label,shape):
            values=[]
            for d in [base,trial]:
                x=np.load(d/f'{step}_{label}.npy',allow_pickle=False)
                if x.dtype!=np.dtype('<f4') or x.shape!=shape or not np.isfinite(x).all():
                    raise ValueError('invalid trace')
                values.append(x)
            return values
        layers=[diff(*pair(f'layer{i}',(1 if step else len(PROMPT),2560))) for i in range(36)]
        a,b=pair('logits',(151936,))
        ids=[int(y.argmax()) for y in (a,b)]
        rows.append(dict(step=step,expected=expected,ref=ids[0],actual=ids[1],logits=diff(a,b),layers=layers))
        if ids!=[expected,expected]:break
    valid=len(rows)==len(EXPECTED) and all(r['ref']==r['actual']==r['expected'] for r in rows)
    if valid:
        for d in (base,trial):
            if len(list(d.glob('*_logits.npy')))!=len(rows):raise ValueError('output beyond EOS')
    return dict(tokens_match=valid,min_layer_cosine=min(l['min_cosine'] for r in rows for l in r['layers']),
                max_layer_abs=max(l['max_abs'] for r in rows for l in r['layers']),
                min_logit_cosine=min(r['logits']['min_cosine'] for r in rows),steps=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('trial',type=Path)
    args=p.parse_args()
    report=inspect(args.base,args.trial)
    print(json.dumps(report,indent=2))
    if not report['tokens_match']:raise SystemExit(1)
