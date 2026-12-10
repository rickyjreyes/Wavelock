"""Exact structural bounds and a public-map hidden-shift negative control."""
import numpy as np

from wavelock.curvature_capacity_v1 import spec, optimized


def first_counting_merger_length() -> int:
    """First fixed payload length exceeding the complete two-field state count.

    The round clock is fixed by framed length, so contributes no multiplicity.
    This proves existence, not an efficient collision search.
    """
    states = spec.P ** (2 * spec.N_CELLS)
    return (states.bit_length() + 7) // 8


def shifted_public_map(secret, query):
    """Candidate public oracle F(x+s)-F(s); never a secure key interface."""
    p = spec.P
    secret = np.asarray(secret, dtype=np.int64).reshape(spec.N, spec.N) % p
    query = np.asarray(query, dtype=np.int64).reshape(spec.N, spec.N) % p
    return (optimized._wave_round((query + secret) % p)
            - optimized._wave_round(secret)) % p


def recover_hidden_shift(public_oracle):
    """Recover the entire 256-cell shift in two public evaluations.

    The frozen wave round is a linear stencil plus -A*u^3. For x=1,
    G(x)+G(-x) = -6*A*s coordinatewise, because linear/odd terms cancel.
    """
    ones = np.ones((spec.N, spec.N), dtype=np.int64)
    p = spec.P
    even = (public_oracle(ones) + public_oracle(-ones)) % p
    inverse = pow((-6 * spec.A) % p, -1, p)
    return (even * inverse) % p


def generic_query_targets(bits: int) -> dict:
    """Ideal-model query exponents, not a WaveLock security lower bound."""
    if type(bits) is not int or bits <= 0:
        raise ValueError("positive integer bit count required")
    return {"classical_preimage": bits, "classical_collision": bits / 2,
            "quantum_preimage": bits / 2, "quantum_collision": bits / 3}
