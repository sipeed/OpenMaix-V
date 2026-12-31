"""Read the exact public Qwen/Qwen3-4B BF16 checkpoint. Read-only, no downloader."""
import hashlib
import json
from pathlib import Path
import numpy as np

REVISION='1cfa9a7208912126459214e8b04321603b3df60c'
SHA=[
 '328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223',
 '6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5',
 'e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1']
INDEX='6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2'
CONFIG='8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a'

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def fp32(words):
    return (words.astype('<u4')<<16).view('<f4')

class Weights:
    def __init__(self,root):
        self.root=Path(root)
        self.tables={}
        index=self.root/'model.safetensors.index.json'
        if digest(index)!=INDEX or digest(self.root/'config.json')!=CONFIG:
            raise ValueError('configuration or index differs from fixed revision')
        self.names=json.loads(index.read_text())['weight_map']

    def open(self,name):
        path=self.root/name
        i=int(name.split('-')[1])
        if name!=f'model-{i:05}-of-00003.safetensors' or not 1<=i<=3 or digest(path)!=SHA[i-1]:
            raise ValueError('unexpected checkpoint shard')
        with path.open('rb') as f:
            size=int.from_bytes(f.read(8),'little')
            if not 1<=size<=1048576:raise ValueError('header length')
            h=json.loads(f.read(size))
        self.tables[name]=h,np.memmap(path,dtype='<u2',mode='r',offset=8+size)

    def bits(self,key):
        name=self.names[key]
        if name not in self.tables:self.open(name)
        h,data=self.tables[name]
        t=h[key]
        lo,hi=t['data_offsets']
        if t['dtype']!='BF16' or lo%2 or hi%2 or not 0<=lo<hi<=2*data.size:
            raise ValueError('unsupported tensor')
        return data[lo//2:hi//2].reshape(t['shape'])

    def __call__(self,key):
        return fp32(self.bits(key))
