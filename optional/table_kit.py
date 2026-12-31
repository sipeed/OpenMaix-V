"""Copy a private packed-head NV kit into a new directory with three table graphs."""
import argparse,shutil
from pathlib import Path
from .table_norm import source,replicate,table
from .qwen_source import digest
from .packed_heads import graphs

def create(src,dest):
    names={'prompt.i32','position.f32','silu.bin','exp2.bin','offsets.txt','format.txt','weights.bin'}
    names.update(k+'.axmodel' for k in ('linear2560','linear4096','linear9728','rms','headrot',
                 'add','gate1536','gate4096','score128','value128','linear2560x2','linear2560x3',
                 'linear2560x4','linear4096x2','linear4096x3','rot2','value2','gate4','score4'))
    hashes={k:h for h,k in (s.split() for s in (src/'SHA256SUMS').read_text().splitlines())}
    if set(hashes)!=names or any(digest(src/k)!=hashes[k] for k in names):raise ValueError('input kit')
    if (src/'format.txt').read_bytes()!=b'fp4\n':raise ValueError('NV kit')
    for k,b in graphs().items():
        if (src/(k+'.axmodel')).read_bytes()!=b:raise ValueError('packed graphs')
    if (src/'exp2.bin').read_bytes()!=table('exp2')+bytes(16):raise ValueError('exp2 table')
    dest.mkdir(mode=0o700)
    for name in sorted(names):
        if name in ('rms.axmodel','rot2.axmodel','value2.axmodel'):
            (dest/name).write_bytes(replicate(source(name[:-8]),1 if name=='rms.axmodel' else 4))
        else:shutil.copyfile(src/name,dest/name)
    (dest/'log2.bin').write_bytes(table('log2')+bytes(16))
    names.add('log2.bin')
    (dest/'SHA256SUMS').write_text(''.join(f'{digest(dest/k)}  {k}\n' for k in sorted(names)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    create(a.src,a.dest)
