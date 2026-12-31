"""Qwen3-VL-4B-Instruct, text only. Keep checkpoints, packets and reference data local."""
import argparse,json,struct
from pathlib import Path
import numpy as np
from .qwen_source import Weights,digest
from .qwen_kit import generate,entries
from .prompt_reference import collect

REVISION='ebb281ec70b05090aa6165b016eac8ec08e71b17'
SHARDS={
    'model-00001-of-00002.safetensors':'30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9',
    'model-00002-of-00002.safetensors':'046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6',
}
INDEX='58a7841d7bff2548dd91577d216274a83cf1b500bc6a534b809d6c1b1707cf2b'
CONFIG='edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d'
TOKENIZER='a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7'
PROMPT=[151644,872,198,11622,44991,100908,100157,68990,1773,151645,198,151644,77091,198]
TEXT='<|im_start|>user\n用三句话介绍北京。<|im_end|>\n<|im_start|>assistant\n'
LIMIT=129-len(PROMPT)

class TextWeights(Weights):
    rope_theta=5e6
    def __init__(self,root):
        self.root=Path(root)
        self.tables={}
        index=self.root/'model.safetensors.index.json'
        if digest(index)!=INDEX or digest(self.root/'config.json')!=CONFIG:
            raise ValueError('Qwen3-VL index or config mismatch')
        mapping=json.loads(index.read_text())['weight_map']
        prefix='model.language_model.'
        self.names={'model.'+k[len(prefix):]:v for k,v in mapping.items() if k.startswith(prefix)}
        if set(self.names)!=set(entries()) or set(self.names.values())!=set(SHARDS):
            raise ValueError('text tower key set')

    def open(self,name):
        path=self.root/name
        if name not in SHARDS or digest(path)!=SHARDS[name]:
            raise ValueError('VL checkpoint checksum')
        with path.open('rb') as f:
            size=int.from_bytes(f.read(8),'little')
            if not 1<=size<=1048576:raise ValueError('header length')
            header=json.loads(f.read(size))
        table={key:header['model.language_model.'+key[6:]] for key,part in self.names.items() if part==name}
        self.tables[name]=table,np.memmap(path,dtype='<u2',mode='r',offset=8+size)

def packet(limit):
    if not 1<=limit<=LIMIT:raise ValueError('14 prompt tokens permit 1..115 predictions')
    return struct.pack('<15I',limit,*PROMPT)

def tokenizer(model):
    from tokenizers import Tokenizer
    path=model/'tokenizer.json'
    if digest(path)!=TOKENIZER:raise ValueError('VL tokenizer checksum')
    t=Tokenizer.from_file(str(path))
    if t.encode(TEXT,add_special_tokens=False).ids!=PROMPT:raise ValueError('VL template')
    return t

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    sub=p.add_subparsers(dest='action',required=True)
    for action in ['kit','reference','original','request','decode']:
        parser=sub.add_parser(action)
        if action in ('kit','reference'):parser.add_argument('library',type=Path)
        parser.add_argument('path',type=Path)
        if action in ('original','request','reference'):parser.add_argument('--limit',default=LIMIT,type=int)
        if action=='reference':parser.add_argument('output',type=Path)
    a=p.parse_args()
    if a.action=='request':
        tokenizer(a.model)
        with a.path.open('xb') as f:f.write(packet(a.limit))
        return
    if a.action=='decode':
        from .short_prompt import decode
        print(decode(tokenizer(a.model),a.path.read_text()))
        return
    w=TextWeights(a.model)
    if a.action=='kit':
        generate(a.model,a.path,a.library,4,'fp4',packed_heads=True,source=w,prompt=PROMPT)
        return
    from .qwen_eval import Decoder,run
    data=packet(a.limit)
    if a.action=='original':
        run(Decoder(w),PROMPT,a.limit,a.path)
        return
    from .qwen_fp4 import LowDecoder,FP4
    engine=LowDecoder(w,FP4(w,a.library,4))
    engine.powers=True
    run(engine,PROMPT,a.limit,a.path)
    with a.output.open('xb') as f:
        for part in collect(a.path,data):f.write(part)
    print('reference bytes',a.output.stat().st_size)

if __name__=='__main__':
    main()
