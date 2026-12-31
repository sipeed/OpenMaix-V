"""Integer coverage for 192-input, 128-output down projection tile."""
import argparse
from pathlib import Path
import numpy as np
from .project_test import save,audit
from .link_rows import container
from tools.projection import compile_tile

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    dest=p.parse_args().out
    dest.mkdir()
    lanes=compile_tile(192)
    audit(lanes,192)
    (dest/'project192.axmodel').write_bytes(container([lanes],[1,12640],[1,128]))
    x=np.arange(1,193,dtype='f')
    save(dest,'sel',x,np.eye(192,dtype='f')[64:])
    rng=np.random.default_rng(1231)
    save(dest,'full',rng.integers(1,7,192).astype('f'),rng.integers(1,8,(128,192)).astype('f'))
