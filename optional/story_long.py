"""Host-only weight format experiment. Fixed prefixes, greedy and forced decode."""
import argparse,json
from pathlib import Path
import numpy as np
import story
from tools.weight_lut import decode,E2M1
from .public_cases import bf16_bits

GRID=np.array([decode(i) for i in range(127)])
FOUR=np.array([decode(i) for i in E2M1[:8]])

def nearest(x,grid):
    hi=np.minimum(np.searchsorted(grid,x),len(grid)-1)
    lo=np.maximum(hi-1,0)
    a,b=x-grid[lo],grid[hi]-x
    return np.where((a<b)|((a==b)&(lo%2==0)),lo,hi)

def convert(w,mode):
    x=np.array(w,'d')
    if mode=='original':return x
    if mode=='bf16':return (bf16_bits(x).astype('<u4')<<16).view('<f4').astype('d')
    if mode=='fp16':return x.astype('<f2').astype('d')
    if mode=='fp8':
        return np.copysign(GRID[nearest(abs(x),GRID)],x)
    if mode!='fp4':raise ValueError(mode)
    padded=np.pad(x,((0,0),(0,-x.shape[1]%16)))
    a=abs(padded).reshape(-1,16)
    s=nearest(a.max(axis=1,keepdims=True)/6,GRID)
    best=np.full_like(s,np.inf,dtype='d')
    y=np.zeros_like(a)
    for d in range(-5,6):
        scale=GRID[(s+d).clip(1,126)]
        z=FOUR[nearest(a/scale,FOUR)]*scale
        err=((a-z)**2).sum(1,keepdims=True)
        y=np.where(err<best,z,y)
        best=np.minimum(err,best)
    return np.copysign(y.reshape(padded.shape)[:,:x.shape[1]],x)

def model(raw,mode):
    w,layers,n=story.weights(raw)
    return convert(w,mode),[{k:convert(v,'original' if k in ('a','f') else mode) for k,v in b.items()} for b in layers],np.array(n)

def rollout(weights,prefix,count,forced=None):
    emb,layers,last=weights
    states=np.empty((5,2,512,4,8))
    log=np.empty((count,512))
    kv=np.empty((count,5,2,32))
    ids=[]
    def norm(x,s):return x*s/np.sqrt((x@x)/64+1e-5)
    for i in range(count):
        token=forced[i] if forced is not None else prefix[i] if i<len(prefix) else int(log[i-1].argmax())
        ids.append(token)
        x=emb[token]
        ang=i*10000.**(-np.arange(4)/4)
        c,s=np.cos(ang),np.sin(ang)
        def rot(z):
            a,b=z[::2].reshape(-1,4),z[1::2].reshape(-1,4)
            return np.stack([a*c-b*s,a*s+b*c],-1).reshape(-1,8)
        for j,b in enumerate(layers):
            h=norm(x,b['a'][0])
            q=rot(b['q']@h).reshape(4,2,8)
            states[j,0,i]=rot(b['k']@h)
            states[j,1,i]=(b['v']@h).reshape(4,8)
            kv[i,j]=states[j,:,i].reshape(2,32)
            k,v=states[j,:,:i+1]
            score=np.einsum('hgd,thd->hgt',q,k)/np.sqrt(8)
            prob=np.exp(score-score.max(-1,keepdims=True))
            a=np.einsum('hgt,thd->hgd',prob/prob.sum(-1,keepdims=True),v)
            x=x+b['o']@a.ravel()
            h=norm(x,b['f'][0])
            g=b['gate']@h
            x=x+b['down']@(g*(b['up']@h)/(1+np.exp(-g)))
        log[i]=emb@norm(x,last)
    if not np.isfinite(log).all() or not np.isfinite(kv).all():raise ValueError('nonfinite')
    return ids,log,kv

def quality(ref,actual,begin=0):
    a,b=ref[begin:],actual[begin:]
    if a.shape!=b.shape or a.shape[1]!=512 or not np.isfinite(b).all():raise ValueError('shape or logits')
    target=a.argmax(1)
    hit=target==b.argmax(1)
    cos=np.sum(a*b,1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    if not np.isfinite(cos).all():raise ValueError('invalid cosine')
    def logp(x):return x-np.logaddexp.reduce(x,axis=1)[:,None]
    p,q=logp(a),logp(b)
    return dict(count=len(a),same=int(hit.sum()),first_mismatch=int(np.argwhere(~hit)[0,0]+begin+1) if not hit.all() else None,
                min_cos=float(cos.min()),mean_cos=float(cos.mean()),mean_kl=float((np.exp(p)*(p-q)).sum()/len(p)),
                greedy_target_ppl=float(np.exp(-q[np.arange(len(q)),target].mean())))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--count',type=int,default=512)
    args=p.parse_args()
    if not 8<=args.count<=512:raise ValueError('count')
    raw=story.read(args.model,1056540,story.MODEL)
    args.out.mkdir()
    report={}
    for mode in ('original','bf16','fp16','fp8','fp4'):
        w=model(raw,mode)
        for prefix in ([1],[1,291],[1,338],[1,385]):
            name=str(prefix[-1])
            ids,free,_=rollout(w,prefix,args.count)
            if mode=='original':
                if prefix==[1] and free[:8].argmax(1).tolist()!=[403,407,261,378,432,383,286,261]:raise ValueError('baseline')
                np.array(ids,'<i4').tofile(args.out/(name+'.i32'))
                np.save(args.out/(name+'.npy'),free)
            fixed=np.fromfile(args.out/(name+'.i32'),'<i4')
            ref=np.load(args.out/(name+'.npy'),allow_pickle=False)
            _,y,kv=rollout(w,prefix,args.count,fixed)
            start=len(prefix)-1
            stats=quality(ref,y,start)
            stats['free_first']=quality(ref,free,start)['first_mismatch']
            np.savez(args.out/(name+'_'+mode+'.npz'),forced=y,keys_values=kv,free=free)
            report.setdefault(name,{})[mode]=stats
            print(name,mode,stats,flush=True)
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
