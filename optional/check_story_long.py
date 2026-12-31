"""Independent scalar reference at all positions under identical prefixes."""
import story
from pathlib import Path
import numpy as np
import sys

def check(root,folder):
    raw=story.read(root,1056540,story.MODEL)
    base=story.weights(raw)
    for name in ('1','291','338','385'):
        ids=np.fromfile(folder/(name+'.i32'),'<i4')
        data=np.load(folder/(name+'_original.npz'),allow_pickle=False)
        if len(ids)!=512 or ids[0]!=1 or (name!="1" and ids[1]!=int(name)):raise ValueError("prefix")
        if data["forced"].shape!=(512,512) or data["keys_values"].shape!=(512,5,2,32):raise ValueError("trace shape")
        if not np.isfinite(data["forced"]).all() or not np.isfinite(data["keys_values"]).all():raise ValueError("nonfinite")
        hist=[[] for _ in range(5)]
        worst=0.
        for i,token in enumerate(ids):
            row={}
            result=story.step(base,hist,token,i,row)
            if result!=data["forced"][i].argmax():raise ValueError("top1")
            if i+1<len(ids) and (i or name=="1") and result!=ids[i+1]:raise ValueError("input")
            kv=[[row['key'+str(j)],row['value'+str(j)]] for j in range(5)]
            worst=max(worst,float(abs(data['keys_values'][i]-kv).max()),float(abs(data['forced'][i]-row['logits']).max()))
        if worst>1e-8:raise ValueError(worst)
        print(name,worst,flush=True)

if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]))
