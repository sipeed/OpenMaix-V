"""Small CPU checks for grouped attention, rotary position and an FFN gate."""
import json
import math


def rotate(x,angle):
    half = len(x)//2
    if not half or len(x)%2 or len(angle)!=half:
        raise ValueError("expected two equally sized halves")
    real,imag = x[:half],x[half:]
    c,s = list(map(math.cos,angle)),list(map(math.sin,angle))
    return ([a*u-b*v for a,b,u,v in zip(real,imag,c,s,strict=True)] +
            [a*v+b*u for a,b,u,v in zip(real,imag,c,s,strict=True)])


def silu(x):
    if x>=0:
        return x/(1+math.exp(-x))
    z=math.exp(x)
    return x*z/(1+z)


def gated(gate,up):
    return [silu(g)*u for g,u in zip(gate,up,strict=True)]


def checks():
    # A quarter-turn on the first pair, no rotation on the second pair.
    x=[3.,2.,4.,5.]
    theta=[math.pi/2,0.]
    rotated=rotate(x,theta)
    restored=rotate(rotated,[-v for v in theta])
    gate=[0.,math.log(3),-math.log(3)]
    up=[4.,2.,2.]
    product=gated(gate,up)
    # 32 query heads, 8 key/value heads. Mark each group with a distinct value.
    # For equal logits, causal attention at token 1 averages the first two rows.
    values=[[10*j+2*i for j in range(8)] for i in range(3)]
    attention=[(values[0][h//4]+values[1][h//4])/2 for h in range(32)]
    targets=[(-4.,2.,3.,5.),x,[0.,1.5*math.log(3),-.5*math.log(3)],
             [10*i+1 for i in range(8) for _ in range(4)]]
    got=[rotated,restored,product,attention]
    for a,b in zip(got,targets,strict=True):
        if not all(math.isclose(u,v,rel_tol=0,abs_tol=1e-12) for u,v in zip(a,b,strict=True)):
            raise ValueError("numerical check failed")
    return dict(origin="cpu_teaching",rope=rotated,inverse=restored,
                swiglu=product,swapped=gated(up,gate),gqa_row1=attention)


if __name__=="__main__":
    print(json.dumps(checks(),allow_nan=False))
