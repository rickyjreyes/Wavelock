"""Exact Candidate C joint merger and reversible lifting alternative D."""
import numpy as np
from wavelock.curvature_capacity_v1 import optimized as old, spec
from wavelock.native_crypto_v2.accumulator import candidate_round, invert_candidate_accumulator, P


def candidate_c_merger(c,clock):
    """Use frozen known constant-wave collision and invert other accumulator."""
    u=np.ones((spec.N,spec.N),dtype=np.int64)
    v=np.full_like(u,504492578)
    wave,target=candidate_round(u,c,clock)
    other=invert_candidate_accumulator(v,target,clock)
    assert np.array_equal(old._wave_round(v),wave)
    return (u,c),(v,other)


def _drive(x,t):
    return (old._weights(t).reshape(spec.N,spec.N)*old._wave_round(x)%P+
            spec.round_constant(t))%P


def round_d(psi,c,t):
    """Two reversible nonlinear shears; no claimed cryptographic permutation security."""
    c1=(c+_drive(psi,2*t))%P
    psi1=(psi+_drive(c1,2*t+1))%P
    return psi1,c1


def invert_d(psi1,c1,t):
    psi=(psi1-_drive(c1,2*t+1))%P
    c=(c1-_drive(psi,2*t))%P
    return psi,c


def reference_hash384_d(message):
    """Independent scalar per-cell round; shared framing/pad specification."""
    from wavelock.curvature_capacity_v1 import reference
    from wavelock.curvature_capacity_v1.evolve import wave_one_round
    from wavelock.curvature_capacity_v1.state import initial_state,CCStateV1
    from wavelock.native_crypto.core import frame
    def drive(x,t):
        v=wave_one_round(x)
        return [((1+(t+1)*spec.WA+(i+1)*spec.WB+(t+1)*(i+1)*spec.WC)*a+
                 spec.round_constant(t))%P for i,a in enumerate(v)]
    def step(state,t):
        c=[(x+y)%P for x,y in zip(state.C,drive(state.psi,2*t))]
        u=[(x+y)%P for x,y in zip(state.psi,drive(c,2*t+1))]
        return CCStateV1(u,c)
    state=initial_state(); clock=0
    padded=reference.pad(frame(b"v3-d-hash384",message))
    blocks=len(padded)//spec.BYTES_PER_BLOCK
    def evolve(s,t):
        for r in range(t,t+spec.T):
            s=step(s,r)
        return s,t+spec.T
    for k in range(blocks):
        reference._inject_block(state,reference.pack_block(padded,k),k,k==blocks-1)
        state,clock=evolve(state,clock)
    out=bytearray()
    for i in range(6):
        bits=0
        for a,b in spec.squeeze_pairs():
            bits=(bits<<1)|int(state.C[a]>state.C[b])
        out.extend(bits.to_bytes(8,"big"))
        if i!=5:
            state,clock=evolve(state,clock)
    return bytes(out)
