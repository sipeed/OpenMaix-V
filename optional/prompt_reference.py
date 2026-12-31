"""Make a private strict reference for a single short request."""
import argparse,json,struct
from pathlib import Path
import numpy as np

def request(packet):
    if not 8<=len(packet)<=516 or len(packet)%4:raise ValueError('packet size')
    limit,*ids=struct.unpack('<%dI'%(len(packet)//4),packet)
    if not 1<=limit<=129-len(ids) or max(ids)>=151936:raise ValueError('request bounds')
    return limit,ids

def collect(src,packet):
    limit,ids=request(packet)
    if json.loads((src/'input.json').read_text())!=ids:raise ValueError('different prompt')
    def row(name,shape):
        x=np.load(src/name,allow_pickle=False)
        if x.shape!=shape or x.dtype!=np.dtype('<f4') or not np.isfinite(x).all():
            raise ValueError(name)
        return x
    for i in range(limit):
        n=1 if i else len(ids)
        yield np.stack([row(f'{i}_layer{j}.npy',(n,2560)) for j in range(36)],axis=1).tobytes()
        scores=row(f'{i}_logits.npy',(151936,))
        yield scores.tobytes()
        if int(scores.argmax()) in (151643,151645):break

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','library','packet','work','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    packet=a.packet.read_bytes()
    limit,ids=request(packet)
    from .table_reference import Weights,LowDecoder,FP4,run
    w=Weights(a.model)
    decoder=LowDecoder(w,FP4(w,a.library,4))
    decoder.powers=True
    run(decoder,ids,limit,a.work)
    data=b''.join(collect(a.work,packet))
    with a.output.open('xb') as f:f.write(data)
    print('reference bytes',len(data))
