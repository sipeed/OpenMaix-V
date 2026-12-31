"""Group eight routed branches and one shared branch in three sets with four-core graphs."""
import argparse,hashlib
from pathlib import Path
import numpy as np
from .moe35 import Layer,Engine,route,cases
from .expert_graph import down
from .shared_x import build
from .parallel_graph import build as parallel
from .device_sim import plan,evaluate
from .public_cases import bf16_bits

def constants(c,s):
    packets=[]
    for r in range(0,len(c),128):
        for j in range(0,c.shape[1],256):
            scales=s[r:r+128,j//8:j//8+32].reshape(128,16,2).transpose(1,0,2)
            packets.extend([c[r:r+128,j:j+256].tobytes(),bytes(512),scales.tobytes()])
    return b''.join(packets)

def images():
    act="""input G f32 512
input U f32 512
input T u8 1728
silu H G T
mul Y H U
return Y"""
    return {n:(build(4,4 if n==4 else 2),parallel(act,n),down(n)) for n in [1,4]}

def replay(e,x):
    ids,prob=route(x,e.w)
    e.prepare(ids)
    reference=e.run(x,'serial')[0]
    graphs={n:tuple(map(plan,rows)) for n,rows in images().items()}
    results=[]
    calls=[]
    def run(graph,data):
        z=evaluate(graph,data)
        calls.append((len(data),len(z)))
        return np.frombuffer(z,'<f4')
    for group in (ids[0,:4],ids[0,4:8],ids[0,8:]):
        n=len(group)
        gate,act,proj=graphs[n]
        parts=[e.q.packed((int(i),'gate_up')) for i in group]
        out=[]
        for j in range(0,n,2):
            raw=bf16_bits(x).tobytes()+b''.join(constants(*v) for v in parts[j:j+2])
            out.append(run(gate,raw)/128)
        a=np.concatenate(out).reshape(n,1024)
        verify=np.vstack([e.q((int(i),'gate_up'),x) for i in group])
        if a.tobytes()!=verify.tobytes():raise ValueError('gate/up')
        act_input=b''.join(row.tobytes()+e.lut for row in a)
        h=run(act,act_input).reshape(n,512)
        parts=[e.q.packed((int(i),'down')) for i in group]
        chunks=[bf16_bits(h).tobytes()]
        for c in range(4):
            for code,scale in parts:
                rows=slice(c*512,(c+1)*512)
                chunks.append(constants(code[rows],scale[rows]))
        z=run(proj,b''.join(chunks)).reshape(4,n,512).transpose(1,0,2).reshape(n,2048)/128
        verify=np.vstack([e.q((int(i),'down'),h[j:j+1]) for j,i in enumerate(group)])
        if z.tobytes()!=verify.tobytes():raise ValueError('down')
        results.extend(z)
    y=(np.stack(results)*prob[0,:,None]).sum(axis=0)
    if y.tobytes()!=reference.tobytes() or len(calls)!=11:raise ValueError('merge')
    print('calls',len(calls),'bytes',np.sum(calls,axis=0),'result',hashlib.sha256(y.tobytes()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('layer',type=Path)
    p.add_argument('library',type=Path)
    a=p.parse_args()
    replay(Engine(Layer(a.layer),a.library,4),next(cases())[1])
