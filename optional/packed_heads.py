"""Replicate independent arithmetic with shared read-only inputs."""
from .qwen_ops import FLOW,replicate

def expand(name,n,names):
    lines=[s.partition('#')[0].split() for s in (FLOW/(name+'.omk')).read_text().splitlines()]
    headers=[]
    body=[]
    outputs=['return']
    for i in range(n):
        def tag(k):return k if k in names or k.isdecimal() else k+str(i)
        for line in lines:
            if not line:continue
            op,*args=line
            if op=='input':
                if not i or args[0] not in names:headers.append([op,tag(args[0])]+args[1:])
            elif op=='return':outputs.extend(map(tag,args))
            else:body.append([op]+list(map(tag,args)))
    return '\n'.join(' '.join(row) for row in headers+body+[outputs])

def sources():
    return dict(rot2=expand('headrot',2,{'Gain','Factor','Epsilon','Cos','Sin'}),
                score4=expand('score128',4,{'K','P','Factor'}),
                value2=expand('value128',2,{'Pad','Table','One','V','P'}),
                gate4='input X f32 2432\ninput U f32 2432\ninput T u8 1728\nsilu S X T\nmul Y S U\nreturn Y')

def graphs():
    return {k:replicate(v,4) for k,v in sources().items()}

def exercise(out):
    import numpy as np
    from .device_sim import evaluate,plan
    from .fraction import table
    from .public_cases import bf16_bits
    from .qwen_ops import lut,packet
    rng=np.random.default_rng(4156)
    def sample(n):return rng.standard_normal(n).astype('<f4')
    models=graphs()
    def compare(name,source,groups):
        base=plan(replicate(source,1))
        raw=b''
        want=b''
        for rows,tail in groups:
            raw+=rows[0]+tail+b''.join(rows[1:])
            want+=b''.join(evaluate(base,z+tail) for z in rows)
        actual=evaluate(plan(models[name]),raw)
        if actual!=want:raise ValueError(name)
        print(name,len(models[name]),len(raw),len(actual))
        if out:
            d=out/name
            d.mkdir()
            for k,data in [('model.axmodel',models[name]),('X.bin',raw),('want_Y.bin',actual)]:
                (d/k).write_bytes(data)
    def source(name):return (FLOW/(name+'.omk')).read_text()
    def rot():
        angles=sample(64)
        c,s=np.cos(angles),np.sin(angles)
        return [sample(128).tobytes() for _ in range(2)],packet(sample(128))+np.r_[c,c,-s,s].astype('<f4').tobytes()
    compare('rot2',source('headrot'),[rot() for _ in range(4)])
    p=bytes(512)+np.ones(128,'<f4').tobytes()
    def bits(n):return bf16_bits(sample(n)).tobytes()
    def score():
        return [bits(128) for _ in range(4)],bits(16384)+p+np.full(128,np.log2(np.e)/np.sqrt(128),'<f4').tobytes()
    compare('score4',source('score128'),[score() for _ in range(4)])
    def value():
        z=sample((2,128))
        z-=z.max(1,keepdims=True)
        t=np.array([0]+[1]*7,'<f4').tobytes()+table('exp2')+bytes(16)+p[512:]
        return [r.tobytes() for r in z],t+bits(16384)+p
    compare('value2',source('value128'),[value() for _ in range(4)])
    compare('gate4',sources()['gate4'],[([sample(4864).tobytes()],lut()) for _ in range(4)])

if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.out:a.out.mkdir()
    exercise(a.out)
