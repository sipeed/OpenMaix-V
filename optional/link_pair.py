"""Rebuild two fixed control-only files offline. No runtime access.
Package compute and I/O control streams into a runnable device graph container.
"""
import argparse
import hashlib
import json
from tools.controlc import compile_source
from pathlib import Path
import flatbuffers as fb
import onnx
from onnx import helper as h
from tools.dispatch import assemble


def wrap(code, output_count=1):
    if type(output_count) is not int or output_count not in (1, 8):
        raise ValueError("unknown output size")
    b=fb.Builder(4096)
    b.ForceDefaults(True)
    def obj(*cols):
        b.StartObject(len(cols))
        for index,spec in reversed(list(enumerate(cols))):
            if spec is None: continue
            if isinstance(spec,tuple):
                ty,value=spec
                getattr(b,'PrependUint'+str(ty)+'Slot')(index,value,0)
            else:b.PrependUOffsetTRelativeSlot(index,spec,0)
        return b.EndObject()
    def vec(*items):
        b.StartVector(4,len(items),4)
        for item in reversed(items): b.PrependUOffsetTRelative(item)
        return b.EndVector()
    entries=[]
    words=[]
    for k,lane in enumerate(code):
        entries.append(obj((8,k),(32,8*len(lane)),(32,8*len(words))))
        words.extend(lane)
    b.StartVector(8,len(words),8)
    for w in reversed(words): b.PrependUint64(w)
    cells=b.EndVector()
    # The one-word control test declares Y but never writes it.
    labels=('X','X_offset','Y','Y_offset')
    pointers=vec(*(obj(b.CreateString(label),(32,i)) for i,label in enumerate(labels)))
    regions=[obj(b.CreateString(label),None,(64,4*output_count if label=="Y" else 4)) for label in labels]
    core=obj(obj(vec(*entries),cells),obj((32,0x700000-0x65c00),(32,0x65c00)),pointers)
    root=obj(obj((8,1),(8,1)),obj((8,4)),None,(8,1),b.CreateString('control_test'),
             obj(vec(regions[0],regions[1],regions[3]),vec(regions[2]),vec(),vec(),vec()),vec(),vec(core))
    b.Finish(root)
    raw=bytes(b.Output())
    name='npu_0_dot_neu'
    tensor=h.make_tensor(name,onnx.TensorProto.UINT8,[len(raw)],raw,raw=True)
    node=h.make_node('neu mode',['X',name],['Y'],name='npu_0',neu_name='npu_0',npu_graph_info='null',outputs_info=json.dumps({'Y':['FP32',[output_count]]}),version=0)
    x,y=[h.make_tensor_value_info(label,onnx.TensorProto.FLOAT,[output_count if label=="Y" else 1]) for label in ('X','Y')]
    g=h.make_graph([node],'ax-model',[x],[y],[tensor],value_info=[x,y])
    m=h.make_model(g,producer_name='control-fixture',ir_version=10,opset_imports=[h.make_opsetid('',18)])
    h.set_model_props(m,{'extra_data':'EgEwIgAoCQ=='})
    return m.SerializeToString()

EXPECTED = {
    'nop': '416dc0cf014c6abff0e87670529a5a16ae8938a9e8bfd1de65cef4a476aa02c5',
    'bypass': 'd3932e4290edd26c277d62b29fa5179dbe4a119a51d8cf3e9f36cd6889ea2880',
}


def build_pair():
    images = {}
    for name, reference in EXPECTED.items():
        source = f'for _ in range(1):\n    {name}(100)'
        assembly, original, _ = compile_source(source)
        body, end = assembly.rsplit('\n', 1)
        if end != 'EXIT':
            raise ValueError('missing exit')
        io = assemble('BARRIER\nINTERRUPT\nEXIT')
        compute = assemble(body + '\nBARRIER\nEXIT')
        if compute[:-2] != original[:-1]:
            raise ValueError('changed control flow')
        image = wrap([io, compute])
        if hashlib.sha256(image).hexdigest() != reference:
            raise ValueError('file differs from board fixture, check package versions')
        images[name] = image
    changes = [(i, x, y) for i, (x, y) in
               enumerate(zip(images['nop'], images['bypass'], strict=True)) if x != y]
    if changes != [(761, 1, 101)]:
        raise ValueError('unexpected jump difference')
    return images


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='optional new directory for the two files')
    args = parser.parse_args()
    pair = build_pair()
    if args.out:
        args.out.mkdir()
    for label, data in pair.items():
        print(label, len(data), hashlib.sha256(data).hexdigest())
        if args.out:
            with (args.out / (label + '_100_1.axmodel')).open('xb') as f:
                f.write(data)
    print('byte 761 (zero-based): 1 -> 101')
