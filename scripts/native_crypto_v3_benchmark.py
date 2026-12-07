"""Reproduce batched Candidate C speedup and structural control timings."""
import json
import platform
import statistics
import time
import numpy as np
from wavelock.native_crypto_v2.candidate_hash import hash384
from wavelock.native_crypto_v2 import merkle
from wavelock.native_crypto_v3 import batch,compact,conjugacy


def measure(fn):
    elapsed=[]
    for _ in range(3):
        t=time.perf_counter()
        result=fn()
        elapsed.append(time.perf_counter()-t)
    return statistics.median(elapsed),result


def main():
    messages=[i.to_bytes(4,"big") for i in range(32)]
    serial,x=measure(lambda:[hash384(m) for m in messages])
    vectorized,y=measure(lambda:batch.hash384_batch(messages))
    assert x==y
    attacks=[]
    for n in (2,3,4):
        s,public=conjugacy.keygen(n)
        shared,ct=conjugacy.encapsulate_experiment(n,public)
        honest,h=measure(lambda:conjugacy.decapsulate_experiment(s,ct))
        attack,a=measure(lambda:conjugacy.recover_public_shared(n,public,ct))
        assert np.array_equal(shared,h) and np.array_equal(shared,a)
        attacks.append({"side":n,"honest_ms":1000*honest,"public_recovery_ms":1000*attack})
    v2=len(merkle.MAGIC)+1+4+16384+8192+48
    v3=len(compact.MAGIC)+1+4+compact.CHAINS*compact.N+48
    print(json.dumps({"environment":platform.platform()+" Python "+platform.python_version(),
        "batch_jobs":32,"serial_seconds":serial,"batch_seconds":vectorized,"speedup":serial/vectorized,
        "signature_wire_bytes_height_1":{"v2":v2,"v3":v3,"reduction_percent":100*(1-v3/v2)},
        "conjugacy_attacks":attacks,"scope":"Timing and sizes only; no security claim."},indent=2))


if __name__=="__main__":
    main()
