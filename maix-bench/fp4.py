"""Four-bit weights: 16 values share one FP8 scale, the whole matrix shares one FP32 scale.

A code has 1 sign bit, 2 exponent bits and 1 mantissa bit, so it can only be
0, 0.5, 1, 1.5, 2, 3, 4 or 6, plus or minus. weight = code x block scale x matrix scale.
"""
import numpy as np

LEVELS = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
GROUP = 16


def fp8_table():
    """The 256 values of FP8 with 4 exponent bits and 3 mantissa bits. Code 0x7F and 0xFF are not numbers."""
    code = np.arange(256)
    sign, exponent, mantissa = np.where(code & 128, -1.0, 1.0), code >> 3 & 15, code & 7
    value = np.where(exponent == 0, mantissa / 8 * 2.0**-6, (1 + mantissa / 8) * 2.0 ** (exponent - 7.0))
    value = (sign * value).astype(np.float32)
    value[[0x7F, 0xFF]] = np.nan
    return value


FP8 = fp8_table()


def nearest(values, table):
    """Index of the nearest entry of a rising table. A tie goes to the even index."""
    right = np.clip(np.searchsorted(table, values), 1, len(table) - 1)
    low, high = values - table[right - 1], table[right] - values
    return np.where((low < high) | ((low == high) & (right % 2 == 1)), right - 1, right)


def pack(weight):
    """float32 [rows, columns] -> (two codes per byte, one FP8 scale code per 16 columns, FP32 scale)."""
    rows, columns = weight.shape
    if columns % GROUP:
        raise ValueError(f"columns must be a multiple of {GROUP}, not {columns}")
    if not np.isfinite(weight).all():
        raise ValueError("weights must be finite")
    largest = np.abs(weight).max()
    matrix_scale = np.float32(largest / (LEVELS[-1] * 448) if largest else 1)
    blocks = weight.reshape(rows, columns // GROUP, GROUP).astype(np.float32)
    scale = nearest(np.abs(blocks).max(-1) / (LEVELS[-1] * matrix_scale), FP8[:127]).astype(np.uint8)
    size = FP8[scale] * matrix_scale
    ratio = blocks / np.where(size > 0, size, 1)[..., None]
    code = nearest(np.minimum(np.abs(ratio), LEVELS[-1]), LEVELS).astype(np.uint8)
    code |= (ratio < 0).astype(np.uint8) << 3
    code = code.reshape(rows, columns)
    return code[:, 0::2] | code[:, 1::2] << 4, scale, matrix_scale


def unpack(packed, scale, matrix_scale):
    """The float32 matrix that the packed one stands for."""
    code = np.stack([packed & 15, packed >> 4], -1).reshape(packed.shape[0], -1)
    value = np.where(code & 8, -1, 1) * LEVELS[code & 7]
    return (value * np.repeat(FP8[scale], GROUP, axis=1) * np.float32(matrix_scale)).astype(np.float32)
