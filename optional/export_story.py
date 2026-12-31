"""Build a fixed length prefill graph and check it against cached decoding."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

try:
    import numpy as np
    import onnx
    from onnx import helper as h, TensorProto as T, numpy_helper as nh
    from onnx.reference import ReferenceEvaluator
except ImportError:
    sys.exit("See docs/onnx.md for optional packages.")

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import story

IDS = [1,403,407,261,378,432,383,286]
TARGET = [403,407,261,378,432,383,286,261]


def build(model,decode=False):
    table,blocks,final = model
    rows = 1 if decode else 8
    def spec(name,*dims):
        return h.make_tensor_value_info(name,T.FLOAT,list(dims))
    inputs = [spec("X",rows,64)]
    outputs = [spec("logits",rows,512)]
    nodes, params = [], []

    def const(x,dtype=np.float32):
        name = "c"+str(len(params))
        params.append(nh.from_array(np.asarray(x,dtype=dtype), name))
        return name

    def op(kind,*args,out=None,**kwargs):
        name = out or "t"+str(len(nodes))
        nodes.append(h.make_node(kind,list(args),[name],name=name,**kwargs))
        return name

    def reshape(x,*shape):
        return op("Reshape",x,const(shape,np.int64))

    def linear(x,w,out=None):
        return op("MatMul",x,const(np.transpose(w)),out=out)

    eps = const([1e-5])
    def rms(x,scale):
        mean = op("ReduceMean",op("Mul",x,x),axes=[1],keepdims=1)
        return op("Mul",op("Div",x,op("Sqrt",op("Add",mean,eps))),const(scale))

    # Rotate adjacent pairs within each 8-dimensional head.
    theta = np.outer(np.arange(8),10000.**(-np.arange(0,8,2)/8))
    if not decode:
        c = const(np.repeat(np.cos(theta),2,axis=1)[:,None,:])
        s = const(np.repeat(np.sin(theta),2,axis=1)[:,None,:])
    else:
        inputs.extend([spec("cos",1,1,8),spec("sin",1,1,8),spec("mask",1,8)])
        c,s = "cos","sin"
    flip = const(np.kron(np.eye(4),[[0,1],[-1,0]]))

    def rope(x,heads,out=None):
        z = reshape(x,rows,heads,8)
        r = op("Add",op("Mul",z,c),op("Mul",op("MatMul",z,flip),s))
        return op("Reshape",r,const([rows,heads*8],np.int64),out=out)

    def repeat_kv(x):
        pair = reshape(x,8,4,1,8)
        return reshape(op("Concat",pair,pair,axis=2),8,8,8)

    mask = "mask" if decode else const(np.triu(np.full((8,8),-10000.),1))
    scale = const([8**-0.5])
    x = "X"
    for i,w in enumerate(blocks):
        z = rms(x,w["a"][0])
        q = reshape(rope(linear(z,w["q"]),8),rows,8,8)
        key, value = "key"+str(i), "value"+str(i)
        k = rope(linear(z,w["k"]),4,key)
        if decode:
            for name in (key,value):
                inputs.append(spec("past_"+name,7,32))
                outputs.append(spec(name,1,32))
            k = op("Concat","past_"+key,k,axis=0)
        k = repeat_kv(k)
        v = linear(z,w["v"],value)
        if decode:
            v = op("Concat","past_"+value,v,axis=0)
        v = repeat_kv(v)
        score = op("MatMul",op("Transpose",q,perm=[1,0,2]),op("Transpose",k,perm=[1,2,0]))
        attention = op("Softmax",op("Add",op("Mul",score,scale),mask),axis=-1)
        y = op("MatMul",attention,op("Transpose",v,perm=[1,0,2]))
        x = op("Add",x,linear(reshape(op("Transpose",y,perm=[1,0,2]),rows,64),w["o"]))
        z = rms(x,w["f"][0])
        gate = linear(z,w["gate"])
        ff = op("Mul",op("Mul",gate,op("Sigmoid",gate)),linear(z,w["up"]))
        x = op("Add",x,linear(ff,w["down"]),out="hidden"+str(i))
    linear(rms(x,final),table,"logits")
    graph = h.make_graph(nodes,"decode8" if decode else "prefill8",inputs,outputs,params)
    net = h.make_model(graph,opset_imports=[h.make_opsetid("",13)],ir_version=8)
    onnx.checker.check_model(net,full_check=True)
    return net


def run(folder,path):
    model = story.weights(story.read(folder/"stories260K.bin",1056540,story.MODEL))
    cache = [[] for _ in range(5)]
    ref = {}
    for pos,token in enumerate(IDS):
        row = {}
        if story.step(model,cache,token,pos,row) != TARGET[pos]:
            raise ValueError("wrong incremental prediction")
        for name, data in row.items():
            ref.setdefault(name,[]).append(data)
    net = build(model)
    raw = net.SerializeToString()
    x = np.array(model[0],dtype="<f4")[IDS]
    result = ReferenceEvaluator(onnx.load_model_from_string(raw)).run(list(ref),{"X":x})
    files = {"prefill8.onnx":raw,"X.f32le":x.tobytes()}
    errors = {}
    for name,y in zip(ref,result,strict=True):
        expected = np.array(ref[name])
        if y.shape != expected.shape or not np.isfinite(y).all():
            raise ValueError("invalid output "+name)
        errors[name] = float(np.abs(y-expected).max())
        if errors[name] > 1e-4:
            raise ValueError(f"{name}: {errors[name]}")
        files[name+".f32le"] = y.astype("<f4").tobytes()
    if result[-1].argmax(axis=1).tolist() != TARGET:
        raise ValueError("wrong prefill prediction")
    info = dict(origin="onnx_cpu_vs_cached_python",board_tested=False,
                ids=IDS,predictions=TARGET,onnx=onnx.__version__,numpy=np.__version__,
                max_abs_errors=errors,source_sha256=story.MODEL,
                sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    path.mkdir()
    for k,v in files.items():
        (path/k).write_bytes(v)
    (path/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    return info


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    try:
        print(json.dumps(run(args.data,args.output),indent=2))
    except (ValueError,OSError) as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        sys.exit(2)
