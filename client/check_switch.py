import os,tempfile,subprocess,sys
from pathlib import Path
import numpy as np
with tempfile.TemporaryDirectory() as tmp:
 p=Path(tmp)
 x=(np.random.default_rng(20261231).integers(-1000,1000,(256,256))%100).astype('<f4')
 x.tofile(p/'X.bin')
 np.roll(np.eye(256,dtype='<f4'),1,axis=1).tofile(p/'W.bin')
 with subprocess.Popen([sys.executable,'-B','stand_in.py','--port','0','--folder',tmp,'--with','switch_backend.py'],stdout=subprocess.PIPE,text=True) as server:
  try:
   host=server.stdout.readline().strip().split()[-1]
   assert host.startswith('127.0.0.1:')
   for mode in ['good','stale']:
    test=p/mode
    test.write_bytes(('switch-'+mode).encode())
    result=subprocess.run(['./pc/switch_flag',test,p,p/('out'+mode)],env=dict(os.environ,NPU_SERVER=host),timeout=25,capture_output=True,text=True)
    print(mode,result.returncode,result.stdout[:100],result.stderr[:120])
    assert (result.returncode==0 and '208/208' in result.stdout) if mode=='good' else (result.returncode!=0 and 'call 1 flag 1' in result.stderr)
  finally: server.terminate()
