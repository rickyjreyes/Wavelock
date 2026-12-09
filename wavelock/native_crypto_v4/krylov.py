"""Exact public-subspace obstruction to commuting spectral filter agreement.

For a public matrix G and generator g, private polynomials a,b publish
a(G)g,b(G)g; shared a(G)b(G)g. A public span solution suffices even
when the secret coefficients are not unique. Not a cryptographic KEM.
"""
import numpy as np
from wavelock.native_crypto_v2.field import P, matvec
from wavelock.native_crypto_v3.conjugacy import stencil


def orbit(matrix, g):
    """Return n columns g, Gg, ..., G^(n-1)g; Cayley-Hamilton spans all powers."""
    g = np.asarray(g, dtype=np.int64).reshape(-1) % P
    n = len(g)
    if not 1 <= n <= 64 or np.shape(matrix) != (n, n):
        raise ValueError("invalid bounded matrix")
    columns = [g]
    for _ in range(n - 1):
        columns.append(matvec(matrix, columns[-1]))
    return np.stack(columns, axis=1)


def apply_filter(matrix, vector, coefficients):
    return matvec(orbit(matrix, vector), coefficients)


def solve_public(matrix, target):
    """Return one exact field solution, including rank-deficient systems."""
    a = np.asarray(matrix, dtype=np.int64) % P
    b = np.asarray(target, dtype=np.int64).reshape(-1, 1) % P
    a = np.concatenate((a, b), axis=1)
    rows, cols = a.shape
    pivots = []
    r = 0
    for j in range(cols - 1):
        candidates = np.flatnonzero(a[r:, j])
        if not len(candidates):
            continue
        i = r + int(candidates[0])
        a[[i, r]] = a[[r, i]]
        a[r] = a[r] * pow(int(a[r, j]), -1, P) % P
        factors = a[:, j].copy()
        factors[r] = 0
        a = (a - factors[:, None] * a[r]) % P
        pivots.append(j)
        r += 1
        if r == rows:
            break
    if np.any(a[r:, -1]):
        raise ValueError("target outside public span")
    result = np.zeros(cols - 1, dtype=np.int64)
    for i, j in enumerate(pivots):
        result[j] = a[i, -1]
    return result


def recover_shared(matrix, generator, public_a, public_b):
    surrogate = solve_public(orbit(matrix, generator), public_a)
    return apply_filter(matrix, public_b, surrogate)


def experiment(side, seed=0):
    matrix = stencil(side)
    n = len(matrix)
    rng = np.random.default_rng(seed)
    g, a, b = [rng.integers(0, P, size=n) for _ in range(3)]
    A, B = apply_filter(matrix, g, a), apply_filter(matrix, g, b)
    shared = apply_filter(matrix, B, a)
    return (np.array_equal(shared, apply_filter(matrix, A, b)) and
            np.array_equal(shared, recover_shared(matrix, g, A, B)))
