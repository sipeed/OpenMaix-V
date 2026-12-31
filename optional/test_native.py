"""Loopback-only checks of the dedicated simulator mode, with no tools on PATH."""
import os
import sys
from pathlib import Path
import subprocess
import tempfile
from .test_device_backend import ROOT,Device,cases
from client import NpuError
from .check_twin import check
from .check_conditional import build,pack,CASES

def samples():
    yield from cases()
    yield check()
    for name in ('branch','loop'):
        model=build(name)
        case=CASES[name]
        for f in case.feeds(1,4):
            yield model,pack(name,f),case.answer(f,1)['Y'].tobytes()

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        args=[sys.executable,'-B',str(ROOT/'client/stand_in.py'),'--port','0','--folder',tmp,'--native']
        with subprocess.Popen(args,stdout=subprocess.PIPE,text=True,env=dict(os.environ,PATH='')) as proc:
            try:
                host=proc.stdout.readline().strip().split()[-1]
                if not host.startswith('127.0.0.1:'):raise RuntimeError('loopback')
                peer=Device(host,timeout=30)
                try:
                    f=Path(tmp)/'model.axmodel'
                    f.write_bytes(b'unsupported')
                    try:peer.load(f)
                    except NpuError as e:
                        if 'not a supported OpenMaix image' not in str(e):raise
                    else:raise ValueError('unknown model accepted')
                    for i,(model,x,y) in enumerate(samples(),1):
                        f.write_bytes(model)
                        g=peer.load(f)
                        got=g.run({'X':x},calls=2)['Y']
                        if got.tobytes()!=y or g.differ:raise ValueError('native replay')
                        print(i,len(x),len(y),'match')
                finally:peer.close()
            finally:proc.terminate()
