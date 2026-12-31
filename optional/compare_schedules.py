"""Compare the final states and complete vocabulary scores of two client schedules."""
import argparse,json
from pathlib import Path
import numpy as np
from .check_qwen_client import check
from .qwen_audit import diff,EXPECTED

def compare(reference,control,trial):
    check(reference,control,'full')
    rows=[]
    for pos in range(31):
        n=2560 if pos<23 else 151936
        def read(folder):
            p=folder/f'{pos}.f32'
            if p.stat().st_size!=4*n:raise ValueError('file length')
            v=np.fromfile(p,'<f4')
            if not np.isfinite(v).all():raise ValueError('nonfinite')
            return v
        a,b=read(control),read(trial)
        row=dict(position=pos,kind='state' if pos<23 else 'logits',
                 different=int((a.view('<u4')!=b.view('<u4')).sum()),**diff(a,b))
        if pos>=23:
            top=int(b.argmax())
            row['same_choice']=top==EXPECTED[pos-23]
            row['gap']=float(b[top]-np.partition(b,-2)[-2])
        rows.append(row)
        if not row.get('same_choice',True):break
    return dict(host_only=True,records=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference','control','trial','out'):p.add_argument(name,type=Path)
    a=p.parse_args()
    results=compare(a.reference,a.control,a.trial)
    with a.out.open('x') as f:json.dump(results,f,indent=2,allow_nan=False)
