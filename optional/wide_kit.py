"""Build wider projections or fold residual additions from a private full table kit."""
from pathlib import Path
from .shared_x import build,plan
from .qwen_source import digest
import argparse,shutil

WIDE=((5,8),(8,5),(19,2))

def extend(src,dst,mode='wide',double_buf=False):
    if mode not in ('wide','fold','both'):raise ValueError('mode')
    names={'prompt.i32','position.f32','silu.bin','exp2.bin','offsets.txt','format.txt','weights.bin'}
    names.update(k+'.axmodel' for k in ('linear2560','linear4096','linear9728','rms','headrot',
                 'add','gate1536','gate4096','score128','value128','linear2560x2','linear2560x3',
                 'linear2560x4','linear4096x2','linear4096x3','rot2','value2','gate4','score4'))
    names.add('log2.bin')
    pairs=[line.split() for line in (src/'SHA256SUMS').read_text().splitlines()]
    sums={k:h for h,k in pairs}
    if len(pairs)!=len(names) or set(sums)!=names:raise ValueError('table kit files')
    if any((src/k).is_symlink() or digest(src/k)!=v for k,v in sums.items()):raise ValueError('table kit digest')
    if (src/'format.txt').read_bytes()!=b'fp4\n':raise ValueError('requires NV')
    from .table_norm import source,replicate,table
    for key in ('rms','rot2','value2'):
        if (src/(key+'.axmodel')).read_bytes()!=replicate(source(key),1 if key=='rms' else 4):
            raise ValueError('table graph')
    for key in ('exp2','log2'):
        if (src/(key+'.bin')).read_bytes()!=table(key)+bytes(16):raise ValueError('table')
    dst.mkdir(mode=0o700)
    for k in sorted(sums):shutil.copyfile(src/k,dst/k)
    graphs=[] if mode=='fold' else [(n,t,False) for n,t in WIDE]
    if mode!='wide':
        groups=[(8,2),(8,3)] if mode=='fold' else [(8,5),(19,2)]
        graphs.extend((n,t,True) for n,t in [(19,1)]+groups)
    if double_buf:
        for base in ((5,1,False),(5,2,False),(5,3,False),(5,4,False),(8,1,False),(19,1,False)):
            if base not in graphs:graphs.append(base)
    for n,t,fold in graphs:
        image=build(n,t,fold,double_buf=double_buf)
        plan(image)
        k=f'linear{n*512}'+(f'x{t}' if t>1 else '')+('r' if fold else '')+'.axmodel'
        with (dst/k).open('wb') as f:f.write(image)
        sums[k]=digest(dst/k)
    (dst/'SHA256SUMS').write_text(''.join(f'{sums[k]}  {k}\n' for k in sorted(sums)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('dst',type=Path)
    p.add_argument('--mode',choices=['wide','fold','both'],default='wide')
    p.add_argument('--double-buf',action='store_true',help='Use 2-slot SDMA/CONV double buffering for linear graphs')
    a=p.parse_args()
    extend(a.src,a.dst,a.mode,double_buf=a.double_buf)
