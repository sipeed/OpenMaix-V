"""Dedicated FP32 row transport container. No device access."""
import json
import flatbuffers as fb
import onnx
from onnx import helper as h
from tools.rows import lower

def build(name, count):
    programs=lower(name,count)
    shape=[count,4096]
    return container(programs,shape,shape)


def container(programs,input_shape,shape,sections=(),per_core=None):
    import math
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
    names=['X','X_offset','Y','Y_offset']
    shared=[]
    if len(programs)>1:
        names.append('_sys_global_sm_base')
        shared.append(obj(b.CreateString(names[-1]),None,(64,48),(8,3)))
    pointers=vec(*(obj(b.CreateString(label),(32,i)) for i,label in enumerate(names)))
    regions=[obj(b.CreateString(label),None,(64,4 if label.endswith('_offset') else 4*math.prod(input_shape if label=='X' else shape))) for label in names[:4]]
    cores=[]
    for index,code in enumerate(programs):
        entries=[]
        words=list(sections if per_core is None else per_core[index])
        for k,lane in enumerate(code):
            entries.append(obj((8,k),(32,8*len(lane)),(32,8*len(words))))
            words.extend(lane)
        b.StartVector(8,len(words),8)
        for w in reversed(words): b.PrependUint64(w)
        cells=b.EndVector()
        core=obj(obj(vec(*entries),cells),obj((32,0x700000-0x65c00),(32,0x65c00)),pointers)
        cores.append(core)
    root=obj(obj((8,1),(8,1)),obj((8,4)),None,(8,1),b.CreateString('row_transfer'),
             obj(vec(regions[0],regions[1],regions[3]),vec(regions[2]),vec(),vec(),vec(*shared)),vec(),vec(*cores))
    b.Finish(root)
    raw=bytes(b.Output())
    name='npu_0_dot_neu'
    tensor=h.make_tensor(name,onnx.TensorProto.UINT8,[len(raw)],raw,raw=True)
    node=h.make_node('neu mode',['X',name],['Y'],name='npu_0',neu_name='npu_0',npu_graph_info='null',outputs_info=json.dumps({'Y':['FP32',shape]}),version=0)
    x,y=[h.make_tensor_value_info(label,onnx.TensorProto.FLOAT,input_shape if label=="X" else shape) for label in ('X','Y')]
    g=h.make_graph([node],'ax-model',[x],[y],[tensor],value_info=[x,y])
    m=h.make_model(g,producer_name='OpenMaix',ir_version=10,opset_imports=[h.make_opsetid('',18)])
    h.set_model_props(m,{'extra_data':'EgEwIgAoCQ=='})
    return m.SerializeToString()


def multi_container(programs,inputs,shape,sections=(),per_core=None):
    """Build a multi-input zero-copy ax-model container (e.g. X, W, optional R -> Y)."""
    import math
    if not inputs or any(not isinstance(n,str) or n=='Y' or n.endswith('_offset') for n,_ in inputs):
        raise ValueError('bad input names')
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
    names=[]
    in_regions=[]
    for iname,ishape in inputs:
        names.extend([iname,iname+'_offset'])
        in_regions.append(obj(b.CreateString(iname),None,(64,4*math.prod(ishape))))
        in_regions.append(obj(b.CreateString(iname+'_offset'),None,(64,4)))
    names.extend(['Y','Y_offset'])
    y_region=obj(b.CreateString('Y'),None,(64,4*math.prod(shape)))
    in_regions.append(obj(b.CreateString('Y_offset'),None,(64,4)))
    shared=[]
    if len(programs)>1:
        names.append('_sys_global_sm_base')
        shared.append(obj(b.CreateString(names[-1]),None,(64,48),(8,3)))
    pointers=vec(*(obj(b.CreateString(label),(32,i)) for i,label in enumerate(names)))
    cores=[]
    for index,code in enumerate(programs):
        entries=[]
        words=list(sections if per_core is None else per_core[index])
        for k,lane in enumerate(code):
            entries.append(obj((8,k),(32,8*len(lane)),(32,8*len(words))))
            words.extend(lane)
        b.StartVector(8,len(words),8)
        for w in reversed(words): b.PrependUint64(w)
        cells=b.EndVector()
        core=obj(obj(vec(*entries),cells),obj((32,0x700000-0x65c00),(32,0x65c00)),pointers)
        cores.append(core)
    root=obj(obj((8,1),(8,1)),obj((8,4)),None,(8,1),b.CreateString('row_transfer'),
             obj(vec(*in_regions),vec(y_region),vec(),vec(),vec(*shared)),vec(),vec(*cores))
    b.Finish(root)
    raw=bytes(b.Output())
    name='npu_0_dot_neu'
    tensor=h.make_tensor(name,onnx.TensorProto.UINT8,[len(raw)],raw,raw=True)
    in_names=[iname for iname,_ in inputs]
    node=h.make_node('neu mode',in_names+[name],['Y'],name='npu_0',neu_name='npu_0',npu_graph_info='null',outputs_info=json.dumps({'Y':['FP32',shape]}),version=0)
    in_vis=[h.make_tensor_value_info(iname,onnx.TensorProto.FLOAT,ishape) for iname,ishape in inputs]
    y_vi=h.make_tensor_value_info('Y',onnx.TensorProto.FLOAT,shape)
    g=h.make_graph([node],'ax-model',in_vis,[y_vi],[tensor],value_info=in_vis+[y_vi])
    m=h.make_model(g,producer_name='OpenMaix',ir_version=10,opset_imports=[h.make_opsetid('',18)])
    h.set_model_props(m,{'extra_data':'EgEwIgAoCQ=='})
    return m.SerializeToString()


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument('plan')
    parser.add_argument('cores',type=int)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    image=build(args.plan,args.cores)
    with args.output.open('xb') as dest:
        dest.write(image)
