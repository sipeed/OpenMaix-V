"""Build our one-token BF16 projections with literal IDMA sections."""
from pathlib import Path
from tools.projection import compile_tile
from tools.idma import program
from .link_rows import container
from .device_sim import plan
import hashlib

def build(k):
    lanes,data=program(compile_tile(k))
    image=container([lanes],[1,(258*k+1024)//4],[1,128],data)
    plan(image)
    return image

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    folder=p.parse_args().out
    folder.mkdir()
    for k in (64,192):
        image=build(k)
        print(k,len(image),hashlib.md5(image).hexdigest())
        (folder/f'project{k}.axmodel').write_bytes(image)
