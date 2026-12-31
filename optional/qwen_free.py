"""Batch independent short prompts, then append one greedy token per live sequence."""
from pathlib import Path
import argparse,json
import tempfile
import numpy as np
from .qwen_scores import Packed,EMB
from .qwen_eval import Decoder,attention
from .qwen_source import Weights,fp32
from .qwen_kit import entries
from .qwen_audit import EXPECTED

class Matrices:
    def __init__(self,w,packed,temp):
        self.bank={}
        with (temp/'bank').open('wb') as f:
            for name in entries():
                raw=w.bits(name)
                if raw.ndim==1:continue
                start=f.tell()
                for j in range(0,len(raw),2048):
                    rows=slice(j,j+2048)
                    r=fp32(raw[rows]) if packed is None else packed.matrix(name,rows)
                    if r.dtype!=np.dtype('<f4') or not np.isfinite(r).all():raise ValueError('matrix')
                    r.tofile(f)
                self.bank[name]=np.memmap(temp/'bank',mode='r',offset=start,dtype='<f4',shape=raw.shape)
    def __call__(self,key,x):return x@self.bank[key].T

class Free(Decoder):
    def cache_length(self,pos):return len(self.history)
    def attend(self,q,k,v,pos):
        out=[]
        for i in self.live:
            current=np.flatnonzero(self.batch==i)
            ids=np.flatnonzero(self.history==i)
            out.append(attention(q[current],k[ids],v[ids],pos[current]))
        return np.vstack(out)

    def generate(self,rows,steps):
        self.history=np.empty(0,'i')
        self.live=list(range(len(rows)))
        outputs=[[] for _ in rows]
        for step in range(steps):
            if not self.live:break
            ids=[];batch=[];pos=[];ends=[]
            for i in self.live:
                p=rows[i]['prompt']
                tokens=p if step==0 else outputs[i][-1:]
                ids.extend(tokens)
                batch.extend([i]*len(tokens))
                pos.extend(range(len(p)) if step==0 else [len(p)+step-1])
                ends.append(len(ids)-1)
            self.batch=np.asarray(batch)
            self.history=np.r_[self.history,self.batch]
            x=self.project.bank[EMB][ids]
            for i in range(36):x=self.block(x,i,np.asarray(pos))
            z=self.normalize(x[ends],self.w('model.norm.weight'))
            logits=self.project(EMB,z)
            if not np.isfinite(logits).all():raise ValueError('logits')
            for i,t in zip(self.live,logits.argmax(1)):outputs[i].append(int(t))
            self.live=[i for i in self.live if outputs[i][-1] not in (151643,151645)]
        return outputs

def run(w,rows,mode,folder,temp):
    packed=Packed(w,folder,mode) if folder else None
    with tempfile.TemporaryDirectory(dir=temp) as tmp:
        weights=Matrices(w,packed,Path(tmp))
        return Free(w,weights).generate(rows,16)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','nv','mx','out'):p.add_argument(name,type=Path)
    args=p.parse_args()
    rows=json.loads((Path(__file__).resolve().parents[1]/'examples/qwen12.json').read_text())
    args.out.mkdir()
    w=Weights(args.model)
    for mode,root in [('original',None),('nv',args.nv),('mx',args.mx)]:
        y=run(w,rows,mode,root,args.out)
        if mode=='original' and y[0]!=EXPECTED:raise ValueError('capital prompt')
        (args.out/(mode+'.json')).write_text(json.dumps(y)+'\n')
        print(mode,len(y),sum(a==r['answer'] for a,r in zip(y,rows)),sum(a[-1] in (151643,151645) for a in y),flush=True)
