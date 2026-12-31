"""Local numerical backend for our own FP32-envelope graph files."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from optional.device_sim import parse,plan,evaluate

class DeviceProgram:
    def __init__(self,data):
        _,n,m,_,cores=parse(data)
        if not 0<n<=6*1024*1024 or not 0<m<=65536 or (n|m)%32:
            raise ValueError('invalid envelope')
        if n>1024*1024:
            from optional.stream_bf16 import build
            from optional.stream_cores import build as low
            from optional.shared_x import build as packed
            from optional.expert_graph import down
            tiles,extra=divmod(m,2048)
            blocks,tail=divmod(n,1024+149504*tiles)
            shared=(not extra and 1<=tiles<=8 and not tail and cores==4 and
                    blocks>=2 and blocks*tiles<=40 and (data==packed(blocks,tiles) or data==packed(blocks,tiles,double_buf=True)))
            if not shared and not extra and 1<=tiles<=8 and cores==4:
                # the same with this core's residual rows added in the graph: 2048*tiles more input bytes
                blocks,tail=divmod(n-2048*tiles,1024+149504*tiles)
                shared=not tail and blocks>=2 and blocks*tiles<=40 and (data==packed(blocks,tiles,True) or data==packed(blocks,tiles,True,double_buf=True))
            passes=(n//cores-512)//67072
            def canonical(kind,block):
                width,rem=divmod(n,block*cores)
                return rem==0 and 2<=width<=24 and data==low(kind,width,cores)
            if not (shared or (m==32768 and n==2396160 and data==down(4))
                    or canonical('g128',36352) or canonical('fp4',38400)
                    or (2<=passes<=38 and data==build(passes,cores))):
                raise ValueError('large input requires canonical stream')
        self.inputs=[('X',3,[1,n//4])]
        self.outputs=[('Y',3,[1,m//4])]
        self.compiled=plan(data)
    def run(self,feeds):
        if set(feeds)!={'X'}:
            raise ValueError('missing or unexpected input')
        return {'Y':evaluate(self.compiled,feeds['X'])}

def load(data):
    if not 0<len(data)<=77824 or b'OpenMaix' not in data[:32]:
        return None
    try:
        return DeviceProgram(data)
    except ValueError:
        return _load_multi(data)


class MultiDeviceProgram:
    """Local numerical backend for canonical multi-input (flat or hardware-loop) OpenMaix graphs."""
    def __init__(self, data, mode, in_sizes, out_size):
        self.data = data
        self.mode = mode
        self.inputs = [(k, 3, [1, sz // 4]) for k, sz in in_sizes.items()]
        self.outputs = [('Y', 3, [1, out_size // 4])]
        self.compiled = None
        if mode == 'flat':
            from optional.device_sim import plan_multi
            self.compiled = plan_multi(data)

    def run(self, feeds):
        if set(feeds) != {k for k, _, _ in self.inputs}:
            raise ValueError('missing or unexpected input')
        if self.mode == 'flat':
            from optional.device_sim import evaluate_multi
            return {'Y': evaluate_multi(self.compiled, feeds)}
        from optional.loop_proj import simulate_loop
        return {'Y': simulate_loop(self.data, feeds)}


def _load_multi(data):
    import onnx
    model = onnx.load_model_from_string(data)
    g = model.graph
    if len(g.input) < 2 or len(g.output) != 1 or model.producer_name != 'OpenMaix':
        raise ValueError('unsupported OpenMaix graph')
    in_sizes = {v.name: v.type.tensor_type.shape.dim[1].dim_value * 4 for v in g.input}
    out_size = g.output[0].type.tensor_type.shape.dim[1].dim_value * 4
    if set(in_sizes) not in ({'X', 'W'}, {'X', 'W', 'R'}):
        raise ValueError('unsupported multi-input tensor names')
    res = 'R' in in_sizes
    if in_sizes['X'] % 1024 or out_size % 2048:
        raise ValueError('unaligned multi-input envelope')
    passes = in_sizes['X'] // 1024
    tiles = out_size // 2048
    if in_sizes['W'] != 4 * tiles * passes * 37376 or (res and in_sizes['R'] != out_size):
        raise ValueError('inconsistent multi-input shapes')
    from optional.loop_proj import build as build_loop
    if 2 <= passes <= 24 and 1 <= tiles <= 300 and data == build_loop(passes, tiles, res):
        return MultiDeviceProgram(data, 'loop', in_sizes, out_size)
    from optional.shared_x import build_multi
    if 2 <= passes <= 24 and 1 <= tiles <= 8 and passes * tiles <= 40:
        if data == build_multi(passes, tiles, res):
            return MultiDeviceProgram(data, 'flat', in_sizes, out_size)
    raise ValueError('multi-input graph must match canonical builder')
