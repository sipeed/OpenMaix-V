"""Piecewise 24-bit tables for SiLU and sigmoid. Use analytic curvature to place samples."""
import numpy as np

ORIGIN=1<<23
TICKS=1<<19

def activation(x,kind):
    if kind not in ('silu','sigmoid'):
        raise ValueError('unknown function')
    return (x if kind=='silu' else 1)/(1+np.exp(-x))

def table(kind):
    # Equalize the leading linear-interpolation error using the analytic second derivative.
    t=(np.arange(20000)-9999.5)*.001
    p=activation(t,'sigmoid')
    second=p*(1-p)*(2+t*(1-2*p) if kind=='silu' else 1-2*p)
    integral=np.r_[0,np.cumsum(np.sqrt(abs(second)+.001))]
    edges=np.searchsorted(integral,np.linspace(0,integral[-1],17))
    fixed=np.rint((edges-10000)*(TICKS/1000)).astype('i8')
    starts=(fixed[:-1]+ORIGIN).astype('<u4')
    inverse=np.rint(2.**37/np.diff(fixed)).astype('<u4')
    positions=np.linspace(fixed[:-1],fixed[1:],32,endpoint=False,axis=1)
    values=activation(np.r_[positions.ravel(),fixed[1:]]/TICKS,kind)
    points=(ORIGIN+np.rint(values*TICKS)).astype('<u4')
    payload=points.view('u1').reshape(-1,4)[:,:3].tobytes()
    return starts.tobytes()+inverse.tobytes()+payload

def outside(kind):
    x=np.array([-10.,10.-2.**-16])
    v=np.rint(activation(x,kind)*TICKS)/TICKS
    return np.array([0,1 if kind=='silu' else 0,x[0],v[0],x[1],v[1]],'<f4')

def apply(x,raw,edge):
    x=np.asarray(x,'<f4')
    if len(raw)!=1712 or not np.isfinite(x).all():raise ValueError('table or input')
    starts,rates=np.frombuffer(raw[:128],'<u4').reshape(2,16).astype('i8')
    points=np.frombuffer(raw[128:],'u1').reshape(-1,3)@np.array([1,256,65536],'i8')
    samples=np.c_[points[:512].reshape(16,32),points[512:]]
    left,right,low,lval,high,hval=edge
    t=np.rint(np.clip(x,low,high).astype('d')*TICKS).astype('i8')+ORIGIN
    row=np.searchsorted(starts,t,side='right').clip(1,16)-1
    phase=np.minimum(np.maximum(t-starts[row],0)*rates[row],(1<<37)-1)
    col,rem=np.divmod(phase,1<<32)
    col=np.minimum(col,31)
    a,b=samples[row,col],samples[row,col+1]
    y=(np.rint(a+(b-a)*(np.rint(rem/2.**15)/2.**17))-ORIGIN)/TICKS
    return np.where(x<low,lval+left*(x-low),np.where(x>=high,hval+right*(x-high),y)).astype('<f4')
