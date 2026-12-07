"""Separate candidate C digest, same framing/absorption, new round and domain."""
import numpy as np
from wavelock.curvature_capacity_v1 import optimized as old, reference, spec
from wavelock.curvature_capacity_v1.evolve import wave_one_round
from wavelock.curvature_capacity_v1.state import CCStateV1, initial_state
from wavelock.native_crypto.core import frame
from .accumulator import candidate_round, P

DOMAIN = b"v2-candidate-c-hash384"


def _reference_round(state, t):
    v = wave_one_round(state.psi)
    n = spec.N
    result = []
    for i, c in enumerate(state.C):
        r, s = divmod(i, n)
        neighbors = ((r-1,s), (r+1,s), (r,s-1), (r,s+1))
        lap = sum(state.C[(rr%n)*n+ss%n] for rr,ss in neighbors) - 4*c
        d = (c+spec.D_C*lap) % P
        weight = (1+(t+1)*spec.WA+(i+1)*spec.WB+(t+1)*(i+1)*spec.WC) % P
        drive = weight*(state.psi[i]+spec.GAMMA*v[i])+spec.round_constant(t)
        result.append((pow(d,5,P)+drive) % P)
    return CCStateV1(v, result)


def _run(message, use_reference):
    padded = reference.pad(frame(DOMAIN, message))
    state = initial_state()
    clock = 0
    def evolve(state, clock):
        if use_reference:
            for t in range(clock, clock+spec.T):
                state = _reference_round(state,t)
        else:
            psi = np.array(state.psi, dtype=np.int64).reshape(spec.N,spec.N)
            c = np.array(state.C, dtype=np.int64).reshape(spec.N,spec.N)
            for t in range(clock,clock+spec.T):
                psi,c = candidate_round(psi,c,t)
            state = CCStateV1(psi.ravel().tolist(),c.ravel().tolist())
        return state,clock+spec.T
    blocks = len(padded)//spec.BYTES_PER_BLOCK
    for k in range(blocks):
        reference._inject_block(state,reference.pack_block(padded,k),k,k==blocks-1)
        state,clock = evolve(state,clock)
    out = bytearray()
    for i in range(6):
        bits = 0
        for a,b in spec.squeeze_pairs():
            bits = (bits<<1) | int(state.C[a]>state.C[b])
        out.extend(bits.to_bytes(8,"big"))
        if i != 5:
            state,clock = evolve(state,clock)
    return bytes(out)


def hash384(message):
    return _run(message, False)


def reference_hash384(message):
    return _run(message, True)
