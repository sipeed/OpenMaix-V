"""Artificial multi-round low-bit projection tests with one reusable slot."""
from pathlib import Path
from tools.two_pass import compile_segments
from .check_segments import outputs,image
from .device_sim import plan,evaluate
from .public_cases import bf16_bits
from .link_rows import container
from .graph_trace import trace

def model(kind,count,bf16):
    lanes,data,n,m=compile_segments(kind,count,bf16,stream=True)
    return container([lanes],[1,n//4],[1,m//4],data)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path)
    root=parser.parse_args().out
    if root:root.mkdir()
    for mode in ('g128','fp4'):
        for count in (2,5,8,19,24):
            x,z=outputs(mode,count,314)
            for narrow in (False,True):
                blob=model(mode,count,narrow)
                y=evaluate(plan(blob),x)
                expected=(bf16_bits(z) if narrow else z).tobytes()
                if y!=expected:raise ValueError('reference mismatch')
                if count<=8 and y!=evaluate(plan(image(mode,count,narrow)),x):
                    raise ValueError('non-streaming mismatch')
                stats=trace(blob)['cores'][0]
                if (stats['macs'],stats['read_bytes'],stats['write_bytes'])!=(65536*count,len(x),len(y)):
                    raise ValueError('trace mismatch')
                print(mode,count,len(blob),len(x),len(y))
                if root and count in (5,19) and narrow==(mode=='fp4'):
                    d=root/f'{mode}{count}'
                    d.mkdir()
                    for key,v in [('model.axmodel',blob),('X.bin',x),('want_Y.bin',y)]:
                        (d/key).write_bytes(v)
