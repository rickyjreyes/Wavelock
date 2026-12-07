"""Exact modular linear algebra for research, not constant time."""
import numpy as np
from wavelock.curvature_capacity_v1 import spec

P = spec.P


def inverse(matrix):
    """Gauss-Jordan over the frozen prime field; products fit int64."""
    a = np.asarray(matrix, dtype=np.int64) % P
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("square matrix required")
    n = len(a)
    a = np.concatenate((a, np.eye(n, dtype=np.int64)), axis=1)
    for j in range(n):
        pivots = np.flatnonzero(a[j:, j])
        if not len(pivots):
            raise ValueError("singular matrix")
        i = j + int(pivots[0])
        a[[j, i]] = a[[i, j]]
        a[j] = a[j] * pow(int(a[j, j]), -1, P) % P
        factors = a[:, j].copy()
        factors[j] = 0
        a = (a - factors[:, None] * a[j]) % P
    return a[:, n:]


def matvec(matrix, vector):
    # Reduce each product before addition; a long int64 dot product can overflow.
    a = np.asarray(matrix, dtype=np.int64) % P
    v = np.asarray(vector, dtype=np.int64).reshape(-1) % P
    if a.ndim != 2 or a.shape[1] != len(v):
        raise ValueError("dimension mismatch")
    return np.sum(a * v % P, axis=1, dtype=np.int64) % P
