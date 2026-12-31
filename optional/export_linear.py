"""Build one known Gemm graph on the host. Does not load external models."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

try:
    import numpy as np
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper as nh
    from onnx.reference import ReferenceEvaluator
except ImportError:
    sys.exit("Optional packages missing. See docs/onnx.md.")


def tensor(a):
    return np.asarray(a,dtype="<f4")


def export(destination):
    p = Path(__file__).resolve().parent.parent/"examples/linear.json"
    fixture = json.loads(p.read_text(encoding="utf-8"))
    x,w,b,expected = (tensor(fixture[k]) for k in ("x","weight","bias","expected"))
    if x.shape != (2,3) or w.shape != (2,3) or b.shape != (2,) or expected.shape != (2,2):
        raise ValueError("unexpected fixture shape")
    node = h.make_node("Gemm",["X","W","bias"],["Y"],transB=1,name="example_linear")
    graph = h.make_graph([node],"tiny_linear",
                         [h.make_tensor_value_info("X",T.FLOAT,[2,3])],
                         [h.make_tensor_value_info("Y",T.FLOAT,[2,2])],
                         [nh.from_array(w,"W"),nh.from_array(b,"bias")])
    model = h.make_model(graph,opset_imports=[h.make_opsetid("",13)],ir_version=8)
    onnx.checker.check_model(model,full_check=True)
    raw = model.SerializeToString()
    result, = ReferenceEvaluator(onnx.load_model_from_string(raw)).run(None,{"X":x})
    np.testing.assert_array_equal(result,expected)
    files = {"linear.onnx":raw,"X.f32le":x.tobytes(),"Y.f32le":expected.tobytes()}
    manifest = dict(origin="onnx_reference_cpu",opset=13,ir=8,numpy=np.__version__,onnx=onnx.__version__,
                    input_shape=list(x.shape),output_shape=list(expected.shape),
                    output=result.tolist(),sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    destination.mkdir()
    for k,v in files.items():
        (destination/k).write_bytes(v)
    data = json.dumps(manifest,indent=2)+"\n"
    (destination/"manifest.json").write_text(data,encoding="utf-8")
    print(data,end="")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("destination",type=Path)
    try:
        export(parser.parse_args().destination)
    except FileExistsError:
        sys.exit("Choose a new directory. No existing files were changed.")
