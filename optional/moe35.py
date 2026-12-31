"""Measure one sparse MLP with actual layer-0 weights and deterministic artificial inputs."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from .qwen_source import digest,fp32
from .qwen_fp4 import FP4
from .check_stream import model
from .qwen_ops import lut
from .device_sim import evaluate,plan
from .graph import build

SHAPES={'experts.gate_up_proj':(256,1024,2048),'experts.down_proj':(256,2048,512),
        'gate.weight':(256,2048),'shared_expert_gate.weight':(1,2048),
        'shared_expert.gate_proj.weight':(512,2048),'shared_expert.up_proj.weight':(512,2048),
        'shared_expert.down_proj.weight':(2048,512)}

class Layer:
    def __init__(self,path):
        info=json.loads(Path(__file__).with_name('moe35_inputs.json').read_text())
        self.data={}
        for key,shape in SHAPES.items():
            p=path/key
            if p.stat().st_size!=2*np.prod(shape) or digest(p)!=info[key]['sha256']:raise ValueError(key)
            self.data[key]=np.memmap(p,dtype='<u2',mode='r',shape=shape)
        self.route=fp32(self.data['gate.weight'])
        self.shared=fp32(self.data['shared_expert_gate.weight'][0])
    def bits(self,name):
        i,op=name
        if i==256:
            def f(a):return self.data['shared_expert.'+a+'_proj.weight']
            return f('down') if op=='down' else np.concatenate((f('gate'),f('up')))
        return self.data['experts.'+op+'_proj'][i]

def timing():
    return dict(route=0,dispatch=0,gate_up=0,activation=0,down=0,merge=0)

def route(x,w):
    scores=x@w.route.T
    ids=np.argsort(-scores,axis=1,kind='stable')[:,:8]
    z=np.take_along_axis(scores,ids,axis=1)
    prob=np.exp(z-z.max(1,keepdims=True))
    prob/=prob.sum(axis=1,keepdims=True)
    shared=1/(1+np.exp(-(x@w.shared)))
    return np.column_stack((ids,np.full(len(x),256))),np.column_stack((prob,shared))

class Engine:
    def __init__(self,w,library,threads):
        self.w=w
        self.q=FP4(w,library,threads)
        self.q.graphs[2048]=plan(model('fp4',4,False))
        self.q.graphs[512]=plan(build("""input X bf16 512
input W u8 32768
input S u8 4608
fp4.f32 Y X W S
return Y"""))
        self.activation=plan(build("""input G f32 512
input U f32 512
input T u8 1728
silu H G T
mul Y H U
return Y"""))
        self.lut=lut()

    def prepare(self,ids):
        for i in np.unique(ids):
            for k in ('gate_up','down'):self.q.packed((int(i),k))

    def run(self,x,mode):
        times=timing()
        clock=time.perf_counter_ns
        start=t=clock()
        ids,prob=route(x,self.w)
        t1=clock()
        times['route']=t1-t
        work={}
        for b,row in enumerate(ids):
            for j,idx in enumerate(row):
                work.setdefault((int(idx),b if mode=='serial' else -1),[]).append((b,j))
        out=np.empty((len(x),9,2048),'<f4')
        times['dispatch']=clock()-t1
        for (idx,_),pairs in work.items():
            begin=clock()
            rows,cols=map(list,zip(*pairs))
            z=x[rows]
            t=clock()
            times['dispatch']+=t-begin
            a=self.q((idx,'gate_up'),z)
            t1=clock()
            times['gate_up']+=t1-t
            h=np.stack([np.frombuffer(evaluate(self.activation,u.tobytes()+self.lut),'<f4') for u in a])
            t2=clock()
            times['activation']+=t2-t1
            y=self.q((idx,'down'),h)
            t3=clock()
            times['down']+=t3-t2
            out[rows,cols]=y
            times['dispatch']+=clock()-t3
        last=clock()
        y=(out*prob[:,:,None]).sum(axis=1)
        times['merge']=clock()-last
        times["overhead"]=clock()-start-sum(times.values())
        return y,len(work),times

def reference(w,x):
    ids,prob=route(x,w)
    out=np.zeros_like(x)
    for i,row in enumerate(ids):
        for j,num in enumerate(row):
            gate,up=np.split(fp32(w.bits((num,'gate_up')))@x[i],2)
            h=gate*up*np.exp(-np.logaddexp(0,-gate))
            out[i]+=prob[i,j]*(fp32(w.bits((num,'down')))@h)
    return out

def cases():
    rng=np.random.default_rng(20261231)
    x=rng.normal(size=(16,2048)).astype('<f4')
    x/=np.sqrt(np.mean(x*x,axis=1,keepdims=True))
    yield 'one',x[:1]
    yield 'repeat16',np.repeat(x[:1],16,axis=0)
    yield 'mixed16',x

def benchmark(engine,repeats):
    records={}
    for name,x in cases():
        ids,_=route(x,engine.w)
        engine.prepare(ids)
        target=reference(engine.w,x)
        first=None
        rows=[]
        for r in range(repeats+1):
            for mode in (['serial','grouped'] if r%2==0 else ['grouped','serial']):
                y,dispatches,times=engine.run(x,mode)
                if not np.isfinite(y).all():raise ValueError('output')
                if first is None:first=y.copy()
                if y.tobytes()!=first.tobytes():raise ValueError('different scheduling result')
                if r:rows.append(dict(mode=mode,round=r,dispatches=dispatches,ns=times))
        cos=(target*y).sum(1)/(np.linalg.norm(target,axis=1)*np.linalg.norm(y,axis=1))
        records[name]=dict(tokens=len(x),distinct=int(np.unique(ids).size),samples=rows,
            min_cosine=float(cos.min()),relative_l2=float(np.linalg.norm(y-target)/np.linalg.norm(target)),
            result_sha256=hashlib.sha256(y.tobytes()).hexdigest())
        print(name,len(x),records[name]['distinct'],float(cos.min()),flush=True)
    return records

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('layer',type=Path)
    p.add_argument('library',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args()
    if not 1<=a.repeats<=100:raise ValueError('repeats')
    result=benchmark(Engine(Layer(a.layer),a.library,a.threads),a.repeats)
    with a.out.open('x') as f:json.dump(dict(host_only=True,weights="E2M1_G16_E4M3FN",threads=a.threads,cases=result),f,indent=2,allow_nan=False)
