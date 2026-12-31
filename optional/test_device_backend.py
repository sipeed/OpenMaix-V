"""Exercise the local server for a mixture of independently generated files."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from .check_graph import check_graph
from .check_groups import case
from .sharded import build
from .check_lowbit import case as packed
from .check_element import case as single

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'client'))
from client import Device

def cases():
    for m,c in [(3,2),(4,2),(4,4)]:
        _,x,y=case(m,2)
        yield build(m,c),x,y
    for mode in ('s8','g128','g16','fp4'):
        yield packed(mode,256)
    for op in ('sum','sqrt','pack16','scale4'):
        yield single(op,128)
    for name in ('vector','residual'):
        d=check_graph(name,128)
        yield d['model.axmodel'],d['X.bin'],d['want_Y.bin']

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        args=[sys.executable,'-B',str(ROOT/'client/stand_in.py'),'--port','0','--folder',tmp,
              '--with',str(ROOT/'optional/device_backend.py')]
        with subprocess.Popen(args,stdout=subprocess.PIPE,text=True) as proc:
            try:
                host=proc.stdout.readline().strip().split()[-1]
                if not host.startswith('127.0.0.1:'):
                    raise RuntimeError('startup')
                peer=Device(host,timeout=10)
                try:
                    for i,(model,x,y) in enumerate(cases(),1):
                        f=Path(tmp)/f'input{i}.axmodel'
                        f.write_bytes(model)
                        g=peer.load(f)
                        got=g.run({'X':x},calls=2)['Y']
                        if got.tobytes()!=y or g.differ:
                            raise ValueError(f'output mismatch {i}')
                        print(i,len(x),len(y),'match')
                finally:peer.close()
            finally:proc.terminate()
