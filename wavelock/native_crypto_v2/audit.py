"""Bounded empirical diagnostics (not security bounds)."""
from wavelock.native_crypto.core import native_hash, _expand
from wavelock.native_crypto_v1.hash_research import hash384 as old384
from .candidate_hash import hash384 as new384


def truncated_collision(limit=2048):
    """Search a 16-bit prefix of the real v0 hash, then compare full digests."""
    if type(limit) is not int or not 1<=limit<=65536:
        raise ValueError("bounded search 1..65536")
    seen={}
    for i in range(limit):
        m=i.to_bytes(4,"big")
        prefix=_expand(b"hash",(m,),2)
        if prefix in seen:
            a=seen[prefix]
            da,db=native_hash(a),native_hash(m)
            assert da[:2]==db[:2]==prefix
            return {"queries":i+1,"prefix":prefix.hex(),"message_a":a.hex(),"message_b":m.hex(),
                    "digest_a":da.hex(),"digest_b":db.hex(),"full_collision":da==db}
        seen[prefix]=m
    return {"queries":limit,"prefix":None,"full_collision":False}


def avalanche(samples=32):
    """Change one bit of a known 32-byte input; descriptive finite sample only."""
    if type(samples) is not int or not 1<=samples<=256:
        raise ValueError("samples must be 1..256")
    base=bytes(32)
    result={}
    for name,fn in (("native256",native_hash),("native384",old384),("candidate_c384",new384)):
        ref=fn(base)
        counts=[]
        for i in range(samples):
            m=bytearray(base); m[i//8]^=1<<(i%8)
            digest=fn(bytes(m))
            counts.append(sum(bin(a^b).count("1") for a,b in zip(ref,digest)))
        result[name]={"bits":len(ref)*8,"samples":samples,"min":min(counts),"max":max(counts),
                      "mean":sum(counts)/len(counts)}
    return result
