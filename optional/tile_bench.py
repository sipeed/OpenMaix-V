"""Run the original dense and expert test shapes as calls to self-compiled tiles."""
import argparse
from functools import lru_cache
import numpy as np
from .collective import CASES
from .device_sim import plan,evaluate
from .stream_cores import build
from .parallel_graph import build as replicate
from .activation_op import build as activation
from .nonlinear import table
from .public_cases import bf16_bits
from .project_test import packed

@lru_cache(None)
def graph(passes,cores):
    if passes==0:
        blob=replicate('input X bf16 256\ninput W bf16 32768\ninput P f32 256\nproject Y X W P\nreturn Y',cores)
    elif passes==1:
        blob=replicate('input X bf16 512\ninput W u8 32768\ninput S u8 4608\nfp4.f32 Y X W S\nreturn Y',cores)
    else:
        blob=build('fp4',passes,cores)
    return plan(blob)

def fp4(x,w,s,g,cores):
    n,k=w.shape[0],x.shape[1]
    if k%512 or w.shape!=(n,k//2) or s.shape!=(n,k//16) or n%(128*cores):raise ValueError('fp4 shape')
    exe=graph(k//512,cores)
    a=bf16_bits(x).reshape(len(x),-1,512)
    y=np.empty((len(x),n),'<f4')
    for start in range(0,n,128*cores):
        blocks=[]
        for i in range(start,start+128*cores,128):
            for j in range(k//512):
                codes=w[i:i+128,j*256:(j+1)*256]
                scales=s[i:i+128,j*32:(j+1)*32].reshape(128,16,2).transpose(1,0,2)
                blocks.append(codes.tobytes()+bytes(512)+scales.tobytes())
        for row,v in enumerate(a):
            raw=b''.join(v[i%len(v)].tobytes()+block for i,block in enumerate(blocks))
            y[row,start:start+128*cores]=np.frombuffer(evaluate(exe,raw),'<f4')
    return y*np.float32(g)

def bf16(x,w,cores):
    n,k=w.shape
    if x.shape[1]!=k or k%256 or n%(128*cores):raise ValueError('bf16 shape')
    exe=graph(0,cores)
    y=np.zeros((len(x),n),'<f4')
    for j in range(0,k,256):
        for i in range(0,n,128*cores):
            for row,v in enumerate(x):
                raw=b''.join(packed(v[j:j+256],w[h:h+128,j:j+256]) for h in range(i,i+128*cores,128))
                y[row,i:i+128*cores]+=np.frombuffer(evaluate(exe,raw),'<f4')
    return y

@lru_cache(None)
def gate_graph(n):
    return plan(activation('silu',n))

def gate(f,x,cores,expert=None):
    def project(a,tag):
        def block(key):
            v=f[key+tag]
            return v if expert is None else v.reshape(16,-1,v.shape[-1])[expert]
        if 'S'+tag not in f:return bf16(a,block('W'),cores)
        return fp4(a,block('W'),block('S'),f['G'+tag][0 if expert is None else expert],cores)
    left,right=project(x,'G'),project(x,'U')
    n=left.shape[1]
    lut=table('silu')+bytes(16)
    for i,(l,r) in enumerate(zip(left,right)):
        raw=l.tobytes()+r.tobytes()+lut
        left[i]=np.frombuffer(evaluate(gate_graph(n),raw),'<f4',n,n*4)
    return project(left,'D')

def experts(f,cores):
    x=f['X']
    scores=x.astype('d')@f['R'].T
    best=np.argsort(-scores,axis=1)[:,:2]
    v=np.take_along_axis(scores,best,axis=1)
    alpha=np.exp(v-v.max(axis=1,keepdims=True))
    alpha/=alpha.sum(axis=1,keepdims=True)
    y=np.zeros_like(x)
    for e in np.unique(best):
        rows,ranks=np.where(best==e)
        y[rows]+=gate(f,x[rows],cores,e)*alpha[rows,ranks,None]
    return y

def test(name,cores,sets):
    case=CASES[name]
    for i,f in enumerate(case.feeds(cores,sets)):
        ref=case.answer(f,cores)['Y'].astype('d')
        if name=='fp4_matmul':y=fp4(f['X'],f['W'],f['S'],f['G'][0],cores)
        elif name=='fp4_gate':y=gate(f,f['X'],cores)
        else:y=experts(f,cores)
        u=y.astype('d')
        cos=(u*ref).sum()/(np.linalg.norm(u)*np.linalg.norm(ref))
        print(name,cores,i,y.shape,cos,case.close,flush=True)
        if not cos>=case.close:raise ValueError('cosine below case threshold')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=['fp4_matmul','fp4_gate','experts','experts_fp4'])
    p.add_argument('--cores',type=int,choices=[1,2,4],required=True)
    p.add_argument('--sets',type=int,choices=[1,2],default=1)
    args=p.parse_args()
    test(args.name,args.cores,args.sets)
