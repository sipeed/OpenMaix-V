"""Compare all cached vectors and logits, and optionally run a loopback native client."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from optional.device_sim import plan,evaluate
from optional.project_idma import build as linked
from optional.groups import text
from optional.graph import build

class NumericTile:
    def __init__(self,k,data,blocks=1):
        self.compiled=plan(data)
        self.k=k
        self.blocks=blocks
        self.inputs=[('X',3,[1,(2*k+blocks*(256*k+1024))//4])]
        self.outputs=[('Y',3,[1,128*blocks])]
    def run(self,inputs):
        data=inputs['X']
        if len(data)!=2*self.k+self.blocks*(256*self.k+1024) or data[-1024:]!=bytes(512)+np.ones(128,'<f4').tobytes():
            raise ValueError('projection data')
        return {'Y':evaluate(self.compiled,data)}

class Fused:
    def __init__(self,image):
        self.program=plan(image)
        self.inputs=[('X',3,[1,self.program[0]//4])]
        self.outputs=[('Y',3,[1,sum(v[3][2]+1 for v in self.program[3])//4])]
    def run(self,inputs):
        return {'Y':evaluate(self.program,inputs['X'])}

def load(data):
    for k in (64,192):
        if data==linked(k):
            return NumericTile(k,data)
    for m in (3,4):
        if data==build(text(m)):
            return NumericTile(64,data,m)
    from optional.story_fused import source,NAMES
    for name in NAMES:
        if data==build(source(name)):return Fused(data)
    from optional.story_heads import rotation,attention_source
    from optional.parallel_graph import build as replicate
    from optional.device_backend import DeviceProgram
    if data==replicate(rotation(),1):return DeviceProgram(data)
    for count in (1,2,4):
        if data==replicate(attention_source(),count):return DeviceProgram(data)
    from optional.check_twin import image as twin
    if data==twin():return DeviceProgram(data)

def check(folder,decode):
    rows=np.fromfile(folder/'trace.f32','<f4').reshape(-1,832)
    if len(rows)!=8 or not np.isfinite(rows).all():
        raise ValueError('expected 8 complete steps')
    errors=[]
    for i,row in enumerate(rows):
        names=[f'{kind}{layer}' for layer in range(5) for kind in ['key','value']]+['logits']
        want=np.concatenate([np.fromfile(decode/f'{i}_out_{name}.f32le','<f4') for name in names])
        if row[320:].argmax()!=want[320:].argmax():
            raise ValueError(f'wrong token at {i}')
        err=np.abs(row-want)
        errors.append([err[:320].max(),err[320:].max()])
    print('8 tokens agree, maximum absolute KV and logit errors',np.max(errors,axis=0))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('decode',type=Path)
    p.add_argument('--loopback',type=Path,nargs=2,metavar=('RUNNER','MODEL_DIR'))
    args=p.parse_args()
    if args.loopback:
        exe,model=args.loopback
        with tempfile.TemporaryDirectory() as tmp:
            cmd=[sys.executable,'-B',str(ROOT/'client/stand_in.py'),'--port','0','--folder',tmp,'--with',str(Path(__file__).resolve())]
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as proc:
                try:
                    host=proc.stdout.readline().strip().split()[-1]
                    if not host.startswith('127.0.0.1:'):
                        raise RuntimeError('stand-in startup')
                    subprocess.run([exe.resolve(),model,args.folder,'8'],check=True,timeout=30,env=dict(os.environ,NPU_SERVER=host))
                finally:
                    proc.terminate()
    check(args.folder,args.decode)
