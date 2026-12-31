"""Generate three- and four-block graphs using the same story weights as the single-block runner."""
from .graph import build
from pathlib import Path
import argparse
import hashlib

def text(m):
    if m not in (3,4):
        raise ValueError('expected 3 or 4 blocks')
    lines=['input X bf16 64']
    for j in range(m):
        lines.extend([f'input W{j} bf16 8192',f'input P{j} f32 256'])
    lines.extend(f'project Y{j} X W{j} P{j}' for j in range(m))
    lines.append('return '+' '.join(f'Y{j}' for j in range(m)))
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    dest=p.parse_args().folder
    dest.mkdir()
    for m in (3,4):
        source=text(m)
        image=build(source)
        (dest/f'group{m}.omk').write_text(source)
        (dest/f'group{m}.axmodel').write_bytes(image)
        print(m,len(image),hashlib.md5(image).hexdigest())
