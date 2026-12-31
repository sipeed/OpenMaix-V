"""Four cores read one contiguous BF16 vector, then their own E2M1 blocks."""
from pathlib import Path
from tools.two_pass import compile_segments
from .link_rows import container,multi_container
from .device_sim import plan,evaluate

def build(passes,tiles=1,residual=False,double_buf=False):
    programs,data=[],[]
    for i in range(4):
        lanes,section,_,_=compile_segments('fp4',passes,stream=True,replica=i,shared_x=True,tiles=tiles,residual=residual,double_buf=double_buf)
        programs.append(lanes)
        data.append(section)
    return container(programs,[1,(passes*(1024+4*37376*tiles)+(2048*tiles if residual else 0))//4],[1,512*tiles],per_core=data)

def build_multi(passes,tiles=1,residual=False):
    """Build a multi-input zero-copy double-buffered graph: X (activations), W (resident weights), optional R (residual)."""
    programs,data=[],[]
    for i in range(4):
        lanes,section,_,_=compile_segments('fp4',passes,stream=True,replica=i,shared_x=True,tiles=tiles,residual=residual,double_buf=True,separate_w=True)
        programs.append(lanes)
        data.append(section)
    inputs=[('X',[1,passes*256]),('W',[1,passes*tiles*4*37376//4])]
    if residual:inputs.append(('R',[1,512*tiles]))
    return multi_container(programs,inputs,[1,512*tiles],per_core=data)

def exercise(passes,out=None):
    from .stream_cores import build as original
    from .low_precision import case
    from .graph_trace import trace
    old=original('fp4',passes,4)
    new=build(passes)
    activations=[]
    constants=[]
    for i in range(4):
        for j in range(passes):
            _,raw,_=case('fp4',512,938+100*i+j)
            if not i:activations.append(raw[:1024])
            constants.append(raw[1024:])
    previous=b''.join(activations[j%passes]+w for j,w in enumerate(constants))
    packed=b''.join(activations+constants)
    expected=evaluate(plan(old),previous)
    actual=evaluate(plan(new),packed)
    if actual!=expected:raise ValueError('different product')
    print(passes,len(new),len(previous),len(packed),sum(c['read_bytes'] for c in trace(new)['cores']),flush=True)
    if out:
        out.mkdir()
        for name,data in [('model.axmodel',new),('X.bin',packed),('want_Y.bin',actual)]:
            (out/name).write_bytes(data)

def repack(src,dest,multi=False,joined=False,packed_heads=False):
    if packed_heads:
        if joined:raise ValueError("incompatible attention modes")
        multi=True
    """Copy a two-position FP4 kit into a new directory with shared X graphs."""
    from .qwen_source import digest
    from .stream_cores import build as original
    import shutil
    names={'prompt.i32','position.f32','silu.bin','exp2.bin','offsets.txt','format.txt','weights.bin'}
    names.update(k+'.axmodel' for k in ('linear2560','linear4096','linear9728','rms','headrot',
                                       'add','gate1536','gate4096','score128','value128'))
    if (src/'format.txt').read_text().strip() not in ('fp4','mx4'):raise ValueError('format')
    if (src/'weights.bin').stat().st_size not in (56970752,53806592):raise ValueError('expected two-position kit')
    sums={line.split()[1]:line.split()[0] for line in (src/'SHA256SUMS').read_text().splitlines()}
    if set(sums)!=names or any(digest(src/k)!=sums[k] for k in names):raise ValueError('kit checksums')
    dest.mkdir(mode=0o700)
    for k in sorted(names):
        if k.startswith('linear'):
            passes=int(k[6:-8])//512
            if (src/k).read_bytes()!=original('fp4',passes,4):raise ValueError('old graph')
            graph=build(passes)
            plan(graph)
            (dest/k).write_bytes(graph)
        else:shutil.copyfile(src/k,dest/k)
    if multi:
        for k,t in [(5,2),(5,3),(5,4),(8,2),(8,3)]:
            name=f"linear{k*512}x{t}.axmodel"
            graph=build(k,t)
            plan(graph)
            (dest/name).write_bytes(graph)
            names.add(name)
    if joined:
        from .qwen_ops import FLOW,replicate
        name="attend128s.axmodel"
        (dest/name).write_bytes(replicate((FLOW/"attend128s.omk").read_text(),4))
        names.add(name)
    if packed_heads:
        from .packed_heads import graphs
        for title,image in graphs().items():
            name=title+".axmodel"
            (dest/name).write_bytes(image)
            names.add(name)
    (dest/'SHA256SUMS').write_text(''.join(f'{digest(dest/k)}  {k}\n' for k in sorted(names)))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    action=p.add_mutually_exclusive_group()
    action.add_argument('--out',type=Path)
    action.add_argument('--repack',type=Path,nargs=2,metavar=('SRC','DEST'))
    p.add_argument("--multi",action="store_true")
    p.add_argument("--joined",action="store_true")
    p.add_argument("--packed-heads",action="store_true")
    a=p.parse_args()
    if a.repack:
        repack(*a.repack,multi=a.multi,joined=a.joined,packed_heads=a.packed_heads)
        raise SystemExit(0)
    if a.out:a.out.mkdir()
    for k in (5,8,19):exercise(k,a.out/str(k) if a.out else None)
