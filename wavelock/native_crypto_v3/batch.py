"""Batched Candidate C hashing/XOF, with unchanged v2 hash semantics.

Also provides an isolated reversible Candidate D digest. No security claim.
"""
from collections import defaultdict
import numpy as np
from wavelock.curvature_capacity_v1 import optimized as old, reference, spec
from wavelock.curvature_capacity_v1.state import initial_state
from wavelock.native_crypto.core import frame, _key, MAX_OUTPUT
from wavelock.native_crypto_v2.candidate_hash import DOMAIN

P=spec.P
N=spec.N


def _lap(x):
    return (np.roll(x,-1,-2)+np.roll(x,1,-2)+np.roll(x,-1,-1)+np.roll(x,1,-1)
            +((P-4)*x)%P)%P


def _wave(x):
    sq=x*x%P
    bm=(spec.B+P-sq)%P
    react=spec.A*(x*bm%P)%P
    return (x+spec.D*_lap(x)%P+react)%P


def _round_c(u,c,t):
    v=_wave(u)
    d=(c+spec.D_C*_lap(c))%P
    sq=d*d%P
    fifth=(sq*sq%P)*d%P
    j=(u+spec.GAMMA*v)%P
    drive=(old._weights(t).reshape(N,N)*j%P+spec.round_constant(t))%P
    return v,(fifth+drive)%P


def _drive(x,t):
    return (old._weights(t).reshape(N,N)*_wave(x)%P+spec.round_constant(t))%P


def _round_d(u,c,t):
    c1=(c+_drive(u,2*t))%P
    return (u+_drive(c1,2*t+1))%P,c1


def expand_batch(domain, records, length, candidate="c"):
    """Each record is a tuple of fields; group by padded length, max 64 jobs."""
    if type(length) is not int or not 0<=length<=MAX_OUTPUT:
        raise ValueError("invalid output length")
    if not isinstance(records,(tuple,list)) or not 1<=len(records)<=64:
        raise ValueError("batch size 1..64")
    if candidate not in ("c","d"):
        raise ValueError("unknown candidate")
    groups=defaultdict(list)
    for i,fields in enumerate(records):
        padded=reference.pad(frame(domain,*fields))
        groups[len(padded)].append((i,padded))
    out=[None]*len(records)
    if not length:
        return [b""]*len(records)
    rnd=_round_c if candidate=="c" else _round_d
    initial=initial_state()
    for size,group in groups.items():
        count=len(group)
        u=np.tile(np.array(initial.psi,dtype=np.int64).reshape(1,N,N),(count,1,1))
        c=np.tile(np.array(initial.C,dtype=np.int64).reshape(1,N,N),(count,1,1))
        clock=0
        blocks=size//spec.BYTES_PER_BLOCK
        for k in range(blocks):
            values=np.array([reference.pack_block(padded,k) for _,padded in group],dtype=np.int64)
            uf=u.reshape(count,-1); cf=c.reshape(count,-1)
            uf[:,:spec.RATE]=(uf[:,:spec.RATE]+values)%P
            cf[:,:spec.RATE]=(cf[:,:spec.RATE]+spec.G*values)%P
            q0,q1=spec.encode_block_counter(k)
            for f in (uf,cf):
                f[:,spec.CAP0]=(f[:,spec.CAP0]+q0*spec.G)%P
                f[:,spec.CAP2]=(f[:,spec.CAP2]+q1*spec.G)%P
                if k==blocks-1:
                    f[:,spec.CAP1]=(f[:,spec.CAP1]+spec.D_TAG)%P
            for t in range(clock,clock+spec.T):
                u,c=rnd(u,c,t)
            clock+=spec.T
        chunks=[bytearray() for _ in group]
        pairs=spec.squeeze_pairs()
        left=[a for a,b in pairs]; right=[b for a,b in pairs]
        for block in range((length+7)//8):
            flat=c.reshape(count,-1)
            packed=np.packbits((flat[:,left]>flat[:,right]).astype(np.uint8),axis=1,bitorder="big")
            for i,data in enumerate(packed):
                chunks[i].extend(data.tobytes())
            if block+1<(length+7)//8:
                for t in range(clock,clock+spec.T):
                    u,c=rnd(u,c,t)
                clock+=spec.T
        for (idx,_),data in zip(group,chunks):
            out[idx]=bytes(data[:length])
    return out


def hash384_batch(messages):
    return expand_batch(DOMAIN,[(m,) for m in messages],48)


def xof_c(message,length):
    return expand_batch(b"v3-c-xof",[(message,)],length)[0]


def kdf_c(key,purpose,context,length=32):
    _key(key)
    if not isinstance(purpose,bytes) or not 1<=len(purpose)<=64:
        raise ValueError("invalid purpose")
    if type(length) is not int or not 1<=length<=MAX_OUTPUT:
        raise ValueError("invalid KDF output length")
    return expand_batch(b"v3-c-kdf",[(key,purpose,context,length.to_bytes(4,"big"))],length)[0]


def hash384_d(message):
    return expand_batch(b"v3-d-hash384",[(message,)],48,candidate="d")[0]
