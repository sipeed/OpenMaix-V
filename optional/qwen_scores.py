"""Forced targets for 12 fixed prompts. Only weight precision changes."""
import argparse,json
from pathlib import Path
import numpy as np
from .qwen_source import Weights,digest
from .qwen_eval import Decoder,attention
from .qwen_kit import entries
from tools.weight_lut import E2M1,decode
EMB='model.embed_tokens.weight'
CODES=np.array([decode(i) for i in E2M1],'<f4')
SCALE=np.array([decode(i) for i in range(256)],'<f4')/128

class Packed:
    def __init__(self,w,path,mode):
        self.mode=mode
        self.data={}
        raw=np.memmap(path/'weights.bin','u1',mode='r')
        size=0
        for key in entries():
            a=w.bits(key)
            if a.ndim==1:
                if a.tobytes()!=raw[size:size+a.nbytes].tobytes():raise ValueError('gain')
                size+=a.nbytes
                continue
            n,k=a.shape
            group=16 if mode=='nv' else 32
            c=raw[size:size+a.size//2].reshape(n,k//2)
            size+=c.size
            q=raw[size:size+a.size//group].reshape(n,k//group)
            size+=q.size
            if mode=='nv' and (q.min()<8 or q.max()>119):raise ValueError('NV scale')
            if mode=='mx' and (q.min()<113 or q.max()>126):raise ValueError('MX scale')
            self.data[key]=c,q
        if size!=len(raw):raise ValueError('trailing bytes')
    def matrix(self,key,rows):
        code,scale=self.data[key]
        u=code[rows]
        q=scale[rows]
        if self.mode=='mx':s=np.ldexp(np.float32(1),q.astype('i2')-127)
        else:s=SCALE[q]
        a=CODES[np.stack([u&15,u>>4],axis=-1)].reshape(len(u),q.shape[1],-1)
        return (a*s[:,:,None]).reshape(len(u),-1)
    def __call__(self,key,x):
        return np.hstack([x@self.matrix(key,slice(i,i+4096)).T for i in range(0,len(self.data[key][0]),4096)])

class Multi(Decoder):
    def cache_length(self,pos):return len(pos)
    def attend(self,q,k,v,pos):
        return np.vstack([attention(q[a:b],k[a:b],v[a:b],pos[a:b]) for a,b in self.spans])

    def scores(self,rows):
        self.spans=[]
        ids=[]
        select=[]
        for r in rows:
            start=len(ids)
            ids+=r['prompt']+r['answer'][:-1]
            self.spans.append((start,len(ids)))
            select.extend(range(start+len(r['prompt'])-1,len(ids)))
        x=self.project.matrix(EMB,ids) if isinstance(self.project,Packed) else self.embed(ids)
        pos=np.concatenate([np.arange(b-a) for a,b in self.spans])
        # No previous cache is used. Use absolute indices in the cache check only.
        for i in range(36):
            self.cache.clear()
            x=self.block(x,i,pos)
        z=self.normalize(x[select],self.w('model.norm.weight'))
        return self.project(EMB,z)

def score(w,rows,nv,mx):
    results={}
    for name,folder in [('original',None),('nv',nv),('mx',mx)]:
        project=Packed(w,folder,name) if folder else None
        logits=Multi(w,project).scores(rows).astype('d')
        logp=logits-np.logaddexp.reduce(logits,axis=1,keepdims=True)
        if not np.isfinite(logp).all():raise ValueError('nonfinite')
        if folder is None:base=logp
        metrics=[]
        start=0
        for r in rows:
            size=len(r['answer'])
            a=base[start:start+size]
            b=logp[start:start+size]
            metrics.append(dict(count=size,agree=int((a.argmax(1)==b.argmax(1)).sum()),
                target_hits=int((b.argmax(1)==r['answer']).sum()),nll=float(-b[np.arange(size),r['answer']].sum()),
                kl=float(np.sum(np.exp(a)*(a-b)))))
            start+=size
        result={k:sum(m[k] for m in metrics) for k in metrics[0]}
        result['ppl']=float(np.exp(result['nll']/start))
        print(name,result,flush=True)
        results[name]=dict(total=result,details=metrics)
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','nv','mx','out'):p.add_argument(k,type=Path)
    a=p.parse_args()
    rows=json.loads((Path(__file__).resolve().parents[1]/'examples/qwen12.json').read_text())
    report=score(Weights(a.model),rows,a.nv,a.mx)
    with a.out.open('x') as f:json.dump(report,f,indent=2,allow_nan=False)
