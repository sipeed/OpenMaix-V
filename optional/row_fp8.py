"""Host reference for per-output-channel E4M3FN linear projections.

Coordinates are logical [out,in]. No target graph or hardware layout is emitted.
The scale convention below is the one used by the small stories260K trials.
"""
import numpy as np

from tools.weight_lut import decode
from .bf16_dot import dot
from .story_long import nearest, GRID


def pack(weights):
    """Encode each nonzero FP32 row with max(abs(row))/240, ties to even."""
    w = np.asarray(weights, dtype='<f4')
    if w.ndim != 2 or not w.size or not np.all(np.isfinite(w)):
        raise ValueError('expected a finite, nonempty weight matrix')
    peak = np.max(np.abs(w), axis=1)
    scales = peak / np.float32(240)
    scales[peak == 0] = 1
    if np.any(scales == 0):
        raise ValueError('scale underflow')
    codes = nearest(np.abs(w) / scales[:, None], GRID)
    return (codes + 128 * np.signbit(w)).astype('u1'), scales


def project(x, codes, scales):
    """One logical row. Round the unscaled dot to FP32 before scaling."""
    x = np.asarray(x, dtype='<f4')
    c = np.asarray(codes)
    s = np.asarray(scales, dtype='<f4')
    if (x.ndim != 1 or not x.size or c.dtype != np.uint8 or c.ndim != 2
            or not c.size or c.shape[1] != x.size or s.shape != (len(c),)):
        raise ValueError('expected [K], uint8 [N,K] and [N]')
    if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(s))
            or np.any((c & 127) == 127)):
        raise ValueError('nonfinite input')
    bits = x.view('<u4')
    rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view('<f4')
    if not np.all(np.isfinite(rounded)) or np.any((rounded != 0) & (np.abs(rounded) < np.finfo('f').tiny)):
        raise ValueError('expected normal or zero BF16 activations')
    weights = np.array([decode(i) for i in range(256)], dtype='<f4')[c]
    pad = -x.size % 16
    if pad:
        rounded = np.pad(rounded, (0, pad))
        weights = np.pad(weights, ((0, 0), (0, pad)))
    result = dot(rounded, weights) * s
    if not np.all(np.isfinite(result)):
        raise ValueError('nonfinite output')
    return result
