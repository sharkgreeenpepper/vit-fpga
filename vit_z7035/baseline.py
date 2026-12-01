"""Exact integer reference; no hardware performance claims."""
import numpy as np

def tiled_matmul(a, b, tile=16):
    if a.dtype != np.int8 or b.dtype != np.int8:
        raise TypeError('Inputs must be int8')
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0] or tile <= 0:
        raise ValueError('Invalid matrix dimensions or tile')
    m,k = a.shape
    n = b.shape[1]
    out = np.zeros((m,n), dtype=np.int64)
    for i in range(0,m,tile):
        for j in range(0,n,tile):
            acc = out[i:i+tile,j:j+tile]
            for p in range(0,k,tile):
                acc += a[i:i+tile,p:p+tile].astype(np.int64) @ b[p:p+tile,j:j+tile].astype(np.int64)
                if np.any(acc > 2147483647) or np.any(acc < -2147483648):
                    raise OverflowError('INT32 accumulator overflow')
    return out.astype(np.int32)
