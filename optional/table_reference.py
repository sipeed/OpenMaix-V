"""Build the ungrouped local reference for the table-power 4B schedule."""
from pathlib import Path
import argparse
from .qwen_audit import PROMPT
from .qwen_source import Weights
from .qwen_eval import run
from .qwen_fp4 import FP4,LowDecoder

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','library','out'):p.add_argument(key,type=Path)
    a=p.parse_args()
    w=Weights(a.model)
    engine=LowDecoder(w,FP4(w,a.library,4))
    engine.powers=True
    run(engine,PROMPT,8,a.out)
