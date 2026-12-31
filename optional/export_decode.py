"""Generate eight tokens from BOS with a fixed seven-slot external KV cache."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from export_story import build, np, ReferenceEvaluator, onnx, story, TARGET

KV = [f"{kind}{i}" for i in range(5) for kind in ("key","value")]


def inputs(table,token,pos,cache):
    theta = np.repeat(pos / (10000.**(np.arange(0,8,2)/8)),2)[None,None,:]
    mask = np.full((1,8),-10000.,dtype="<f4")
    mask[0,:pos] = 0
    mask[0,7] = 0
    return dict(X=np.array([table[token]],dtype="<f4"),
                cos=np.cos(theta).astype("<f4"),sin=np.sin(theta).astype("<f4"),
                mask=mask,**cache)


def run(folder,path):
    model = story.weights(story.read(folder/"stories260K.bin",1056540,story.MODEL))
    raw = build(model,decode=True).SerializeToString()
    runtime = ReferenceEvaluator(onnx.load_model_from_string(raw))
    cache = {"past_"+k:np.zeros((7,32),dtype="<f4") for k in KV}
    cpu = [[] for _ in range(5)]
    trace, files = [], {"decode8.onnx":raw}
    token = 1
    for pos,wanted in enumerate(TARGET):
        feed = inputs(model[0],token,pos,cache)
        expected = {}
        ref = story.step(model,cpu,token,pos,expected)
        result = runtime.run(["logits"]+KV,feed)
        errors = {}
        for name,actual in zip(["logits"]+KV,result,strict=True):
            target = np.array([expected[name]])
            if actual.shape!=target.shape or not np.isfinite(actual).all():
                raise ValueError("bad tensor "+name)
            errors[name] = float(np.max(np.abs(actual-target)))
            if errors[name] > 1e-4:
                raise ValueError(f"step {pos}, {name}: {errors[name]}")
            files[f"{pos}_out_{name}.f32le"] = actual.astype("<f4").tobytes()
        pred = int(result[0].argmax())
        if pred != ref or pred != wanted:
            raise ValueError("wrong prediction")
        for name,array in feed.items():
            files[f"{pos}_in_{name}.f32le"] = array.tobytes()
        # Negative control: corrupt only the historical tensors for this call.
        blank = {k:(np.zeros_like(v) if k.startswith("past_") else v) for k,v in feed.items()}
        cleared, = runtime.run(["logits"],blank)
        delta = float(np.max(np.abs(result[0]-cleared)))
        if not np.isfinite(delta) or (pos == 0 and delta != 0) or (pos > 0 and delta < 1e-4):
            raise ValueError("cache control failed")
        trace.append(dict(position=pos,token=token,prediction=pred,errors=errors,
                          cleared_prediction=int(cleared.argmax()),cleared_max_diff=delta))
        if pos < 7:
            for name,value in zip(KV,result[1:],strict=True):
                cache["past_"+name][pos] = value[0]
        token = pred
    manifest = dict(origin="onnx_cpu_decode",board_tested=False,
                    onnx=onnx.__version__,numpy=np.__version__,trace=trace,
                    sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    path.mkdir()
    for name,b in files.items():
        (path/name).write_bytes(b)
    (path/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    return manifest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    try:
        data=run(args.data,args.output)
        print(json.dumps(data["trace"],indent=2))
    except (OSError,ValueError) as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        sys.exit(2)
