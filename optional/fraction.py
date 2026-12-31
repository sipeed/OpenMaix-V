"""Generate 16 uniform intervals with 32 linear pieces each, in unsigned Q24."""
import numpy as np

ONE=1<<24

def table(name):
    if name not in ('exp2','log2'):raise ValueError(name)
    step=np.arange(513,dtype='d')/512
    y=np.exp2(step)-1 if name=='exp2' else np.log2(1+step)
    clipped=np.rint(ONE*y).clip(0,ONE-1).astype('<u4')
    values=np.r_[clipped[:512],clipped[32::32]]
    start=np.arange(16,dtype='<u4')*(ONE//16)
    inverse=np.full(16,1<<17,'<u4')
    return start.tobytes()+inverse.tobytes()+values.view('u1').reshape(-1,4)[:,:3].tobytes()

def apply(x,raw,name):
    if not np.isfinite(x).all() or len(raw)!=1712:raise ValueError('fraction argument')
    blocks,rates=np.frombuffer(raw[:128],'<u4').reshape(2,16)
    if not np.array_equal(blocks,np.arange(16)*(ONE//16)) or not np.all(rates==1<<17):
        raise ValueError('uniform fraction tables only')
    if name=='exp2':
        if np.max(abs(x))>120:raise ValueError('unsupported exp2 domain')
        exp=np.floor(x).astype('i4')
        digits=np.rint((x.astype('d')-exp)*ONE).astype('i8')
        exp+=digits==ONE
        digits%=ONE
    elif name=='log2':
        if np.any(x<np.finfo('f').tiny):raise ValueError('log2 requires positive normal data')
        m,exp=np.frexp(x.astype('d'))
        digits=((2*m-1)*ONE).astype('i8')
        exp-=1
    else:raise ValueError(name)
    v=np.frombuffer(raw[128:],'u1').reshape(-1,3)@np.array([1,256,65536],'i8')
    row=np.column_stack((v[:512].reshape(16,32),v[512:]))
    index,rem=np.divmod(digits,ONE//512)
    r,c=np.divmod(index,32)
    y=np.rint(row[r,c]+(row[r,c+1]-row[r,c])*(rem/(ONE//512)))
    if name=='exp2':
        mantissa=(ONE+y.astype('i8')+1)>>1
        return np.ldexp(mantissa.astype('d'),exp-23).astype('<f4')
    return (exp+y/ONE).astype('<f4')
