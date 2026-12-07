"""Negative control for a naive iteration-count key agreement; NOT a KEM.

If an honest party computes F^a by a serial loop, an observer of F^a(g)
can enumerate the same orbit from g for at most a steps, finding an exponent
that is sufficient to reproduce the shared state. This only rules out the
specified naive construction, not every future WaveLock-native KEM.
"""
import numpy as np

from wavelock.curvature_capacity_v1.optimized import _wave_round, iv_psi


def orbit_negative_control(a: int, b: int) -> dict:
    """Demonstrate the bounded public-orbit obstruction reproducibly."""
    if type(a) is not int or type(b) is not int or not (1 <= a <= 128 and 1 <= b <= 128):
        raise ValueError("experiment only: exponents in 1..128")

    def iterate(state, count):
        for _ in range(count):
            state = _wave_round(state)
        return state

    generator = iv_psi()
    public_a = iterate(generator, a)
    public_b = iterate(generator, b)
    shared = iterate(public_b, a)
    state = generator
    for steps in range(a + 1):
        if np.array_equal(state, public_a):
            # Even if the orbit has merged or cycled, equal public states
            # imply equal states after applying the same F^b.
            reconstructed = iterate(public_b, steps)
            return {"recovered_steps": steps, "search_rounds": steps,
                    "agrees": bool(np.array_equal(shared, reconstructed))}
        state = _wave_round(state)
    raise AssertionError("the public orbit must contain the public state")
