"""Check a local strict VL short-request log against the separate reference."""
import argparse,json
from pathlib import Path
import numpy as np
from .vl_text import packet,PROMPT
from .prompt_reference import request
from .full_timing import summarize

def choices(data,reference):
    limit,ids=request(data)
    if data!=packet(limit):raise ValueError('expected the 14-token VL request')
    tokens=[]
    with reference.open('rb') as f:
        for i in range(limit):
            size=(len(ids) if i==0 else 1)*36*2560+151936
            row=np.fromfile(f,'<f4',size)
            if row.size!=size or not np.isfinite(row).all():raise ValueError('invalid reference')
            tokens.append(int(row[-151936:].argmax()))
            if tokens[-1] in (151645,151643):break
        if f.read(1):raise ValueError('extra reference bytes')
    return dict(prompt_count=len(PROMPT),predictions=tokens,limit=limit)

def audit(data,reference,log):
    case=choices(data,reference)
    result=summarize(log,case)
    m=result['predicted']
    if result['calls']!=972*(13+m)+39*m:raise ValueError('expected 27 calls per layer')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('request','reference','log'):parser.add_argument(name,type=Path)
    a=parser.parse_args()
    print(json.dumps(audit(a.request.read_bytes(),a.reference,a.log.read_text()),indent=2,allow_nan=False))
