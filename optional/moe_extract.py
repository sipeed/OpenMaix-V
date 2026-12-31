"""Copy seven verified layer-0 BF16 tensors from local Qwen3.5-35B-A3B files."""
from pathlib import Path
import argparse,json,hashlib
from .qwen_source import digest

REVISION='2508b2437e382c605eb0fc52b83f5545960f6b4a'
INDEX='d8d0b7ca4e61ae107e3e87a3ff21136b3ac7c789e64bb24267227ca804e04205'
CONFIG='5e4d7f74fec2f360eb9cfbfcd6ec0c4c76e684d3a11caaed259d9fd9bfbc7944'

def extract(src,dst):
    idx=src/'model.safetensors.index.json'
    if digest(idx)!=INDEX or digest(src/'config.json')!=CONFIG:raise ValueError('wrong revision')
    names=json.loads(idx.read_text())['weight_map']
    plan=json.loads(Path(__file__).with_name('moe35_inputs.json').read_text())
    dst.mkdir(mode=0o700)
    for key,spec in plan.items():
        full='model.language_model.layers.0.mlp.'+key
        filename=f"model.safetensors-{spec['shard']:05}-of-00014.safetensors"
        if names[full]!=filename or Path(key).name!=key:raise ValueError('wrong file')
        h=hashlib.sha256()
        with (src/filename).open('rb') as f:
            n=int.from_bytes(f.read(8),'little')
            if not 1<=n<=1048576:raise ValueError('header size')
            row=json.loads(f.read(n))[full]
            start,end=[o+8+n for o in row['data_offsets']]
            if row['dtype']!='BF16' or (start,end)!=(spec['start'],spec['stop']):raise ValueError('tensor bounds')
            f.seek(start)
            with (dst/key).open('xb') as g:
                remaining=end-start
                while remaining>0:
                    chunk=f.read(min(remaining,4<<20))
                    if not chunk:raise ValueError('short shard')
                    h.update(chunk)
                    g.write(chunk)
                    remaining-=len(chunk)
        if h.hexdigest()!=spec['sha256']:raise ValueError(f'unexpected tensor {key}')
        print(key,end-start)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    extract(a.source,a.dest)
