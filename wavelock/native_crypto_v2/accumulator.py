"""Exact arbitrary-state merger family and alternative accumulator round."""
from functools import lru_cache
import numpy as np
from wavelock.curvature_capacity_v1 import optimized as old, spec
from .field import inverse, matvec, P

POWER = 5
POWER_INVERSE = pow(POWER, -1, P - 1)


def diffusion_matrix():
    n = spec.N
    a = np.zeros((n*n, n*n), dtype=np.int64)
    for i in range(n*n):
        r, c = divmod(i, n)
        a[i, i] = (1 - 4*spec.D_C) % P
        for rr, cc in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
            a[i, (rr % n)*n + cc % n] += spec.D_C
    return a


@lru_cache(maxsize=1)
def diffusion_inverse():
    a = inverse(diffusion_matrix())
    a.setflags(write=False)
    return a


def diffuse(c):
    c = np.asarray(c, dtype=np.int64).reshape(spec.N, spec.N) % P
    return (c + spec.D_C * old._lap_C(c)) % P


def reflected_preimage(c, mask):
    """Select any subset of 256 scalar quadratic roots at fixed wave state."""
    d = diffuse(c).reshape(-1)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if len(mask) != spec.N_CELLS:
        raise ValueError("one mask bit per cell required")
    other = (-spec.MU * pow(spec.A_C, -1, P) - d) % P
    chosen = np.where(mask, other, d)
    return matvec(diffusion_inverse(), chosen).reshape(spec.N, spec.N)


def candidate_round(psi, c, clock):
    """Candidate C: x^5 accumulator permutation, additive wave injection."""
    v = old._wave_round(psi)
    d = diffuse(c).reshape(-1)
    square = d*d % P
    fifth = (square*square % P)*d % P
    u = psi.reshape(-1)
    j = (u + spec.GAMMA*v.reshape(-1)) % P
    drive = (old._weights(clock)*j % P + spec.round_constant(clock)) % P
    return v, ((fifth+drive) % P).reshape(spec.N, spec.N)


def invert_candidate_accumulator(psi, c_next, clock):
    """Public inverse conditioned on previous psi; not a cryptographic trapdoor."""
    v = old._wave_round(psi)
    j = (psi.reshape(-1) + spec.GAMMA*v.reshape(-1)) % P
    drive = (old._weights(clock)*j % P + spec.round_constant(clock)) % P
    y = (c_next.reshape(-1) - drive) % P
    d = [pow(int(x), POWER_INVERSE, P) for x in y]
    return matvec(diffusion_inverse(), d).reshape(spec.N, spec.N)
