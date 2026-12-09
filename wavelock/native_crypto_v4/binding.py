"""Candidate D state-level binding for a fixed prefix and a single varied block.

Not a digest-binding or general multi-block theorem.
"""
import numpy as np
from wavelock.curvature_capacity_v1 import spec, reference
from wavelock.native_crypto_v3.joint import round_d, invert_d


def _offset(block, k, last):
    if not isinstance(block, bytes) or len(block) != spec.BYTES_PER_BLOCK:
        raise ValueError("one exact packed block required")
    if type(k) is not int or k < 0 or k >= 1 << 32 or type(last) is not bool:
        raise ValueError("invalid block position")
    u = np.zeros(spec.N_CELLS, dtype=np.int64)
    c = u.copy()
    vals = reference.pack_block(block, 0)
    u[:spec.RATE] = vals
    c[:spec.RATE] = spec.G * np.array(vals)
    q0, q1 = spec.encode_block_counter(k)
    u[spec.CAP0] = c[spec.CAP0] = q0 * spec.G % spec.P
    u[spec.CAP2] = c[spec.CAP2] = q1 * spec.G % spec.P
    if last:
        u[spec.CAP1] = c[spec.CAP1] = spec.D_TAG
    return u.reshape(spec.N,spec.N), c.reshape(spec.N,spec.N)


def absorb_block(state, block, k, last):
    offset = _offset(block, k, last)
    u, c = [(x+y)%spec.P for x,y in zip(state,offset)]
    for t in range(k*spec.T,(k+1)*spec.T):
        u,c = round_d(u,c,t)
    return u,c


def _undo_rounds(state,k):
    u,c = state
    for t in reversed(range(k*spec.T,(k+1)*spec.T)):
        u,c = invert_d(u,c,t)
    return u,c


def rewind_known_block(state, block, k, last):
    return tuple((x-y)%spec.P for x,y in zip(_undo_rounds(state,k),_offset(block,k,last)))


def recover_block(prefix, next_state, k, last):
    """Recover one varied block given its exact prior full state and next full state."""
    injected = _undo_rounds(next_state,k)
    vals = ((injected[0]-prefix[0])%spec.P).ravel()[:spec.RATE]
    if np.any(vals >= 1 << 24):
        raise ValueError("not a packed byte block")
    block = b"".join(int(v).to_bytes(3,"little") for v in vals)
    if not all(np.array_equal(a,b) for a,b in zip(absorb_block(prefix,block,k,last),next_state)):
        raise ValueError("state inconsistent with prefix and block")
    return block
