"""Replay the projection and vocabulary matrices of the pinned 4B model.

The host still performs norms, rotation, masked attention, activations, residuals,
cache updates, embedding lookup and token selection.
"""
import argparse
import json
from pathlib import Path
from .bf16_cpu import Batch,bf16_bits
from .qwen_source import Weights
from .qwen_eval import Decoder,run

class Project:
    def __init__(self,w,library,threads):
        self.w=w
        self.batch=Batch(library,threads)
    def __call__(self,name,x):
        v=bf16_bits(x.copy(order='C'))
        return self.batch(v,self.w.bits(name))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('ids',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('library',type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--graphs',action='store_true',help='Also interpret normalized heads, RMS, gates, residuals')
    p.add_argument('--attention',action='store_true',help='Also interpret masked BF16 attention, implies --graphs')
    a=p.parse_args()
    w=Weights(a.model)
    decoder=Decoder
    if a.graphs:
        from .qwen_ops import GraphDecoder
        decoder=GraphDecoder
    if a.attention:
        from .qwen_ops import AttentionDecoder
        decoder=AttentionDecoder
    run(decoder(w,Project(w,a.library,a.threads)),json.loads(a.ids.read_text()),a.steps,a.out)
