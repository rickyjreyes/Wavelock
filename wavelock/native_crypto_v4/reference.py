"""Scalar Candidate D expansion; independent rounds, shared frozen framing."""
from wavelock.curvature_capacity_v1 import spec, reference
from wavelock.curvature_capacity_v1.evolve import wave_one_round
from wavelock.curvature_capacity_v1.state import initial_state, CCStateV1
from wavelock.native_crypto.core import frame, MAX_OUTPUT

P = spec.P


def _drive(x,t):
    return [(w*a+spec.round_constant(t))%P for i,a in enumerate(wave_one_round(x))
            for w in [1+(t+1)*spec.WA+(i+1)*spec.WB+(t+1)*(i+1)*spec.WC]]


def _round(state,t):
    c = [(a+b)%P for a,b in zip(state.C,_drive(state.psi,2*t))]
    u = [(a+b)%P for a,b in zip(state.psi,_drive(c,2*t+1))]
    return CCStateV1(u,c)


def expand(domain, fields, length):
    if type(length) is not int or not 0<=length<=MAX_OUTPUT:
        raise ValueError("invalid length")
    padded = reference.pad(frame(domain,*fields))
    state = initial_state()
    clock = 0
    def advance(s,t):
        for i in range(t,t+spec.T):
            s = _round(s,i)
        return s,t+spec.T
    blocks = len(padded)//spec.BYTES_PER_BLOCK
    for k in range(blocks):
        reference._inject_block(state,reference.pack_block(padded,k),k,k==blocks-1)
        state,clock = advance(state,clock)
    out = bytearray()
    for i in range((length+7)//8):
        value = 0
        for a,b in spec.squeeze_pairs():
            value = (value<<1)|int(state.C[a]>state.C[b])
        out.extend(value.to_bytes(8,"big"))
        if i+1<(length+7)//8:
            state,clock = advance(state,clock)
    return bytes(out[:length])
