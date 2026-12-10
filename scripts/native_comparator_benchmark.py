"""Run from the checkout with python -m scripts.native_comparator_benchmark.

Optional benchmark dependencies: cryptography 50.0.0 and slh-dsa 0.2.5.
Reports implementation latency for a 32-byte message; security levels differ.
"""
import hashlib
import json
import platform
import secrets
import statistics
import time
from importlib.metadata import version

import slhdsa
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from wavelock.native_crypto import (
    NativeSigningKey, native_hash, native_kdf, native_xof, seal, verify,
)


def main():
    message = bytes(range(32))
    key = secrets.token_bytes(32)
    rows = {}

    def measure(name, operation, samples=3):
        times = []
        for _ in range(samples):
            start = time.perf_counter_ns()
            result = operation()
            times.append(time.perf_counter_ns() - start)
        rows[name] = {"samples": samples, "median_ns": statistics.median(times)}
        return result

    measure("v0 hash", lambda: native_hash(message))
    measure("SHA-256", lambda: hashlib.sha256(message).digest(), 101)
    measure("v0 XOF", lambda: native_xof(message, 32))
    measure("SHAKE256", lambda: hashlib.shake_256(message).digest(32), 101)
    measure("v0 KDF", lambda: native_kdf(key, message))
    measure("HKDF-SHA256", lambda: HKDF(hashes.SHA256(), 32, None, message).derive(key), 101)
    measure("v0 seal", lambda: seal(key, message))
    cipher = ChaCha20Poly1305(key)
    measure("ChaCha20-Poly1305 seal", lambda: cipher.encrypt(secrets.token_bytes(12), message, b""), 101)

    # A fresh key for each OTS sample. Key generation is outside signature timing.
    pairs = [NativeSigningKey() for _ in range(3)]
    keys = iter(pairs)
    sig = measure("v0 OTS sign", lambda: next(keys).sign(message))
    assert measure("v0 OTS verify", lambda: verify(pairs[-1].public_key, message, sig))

    signing = mldsa.MLDSA44PrivateKey.generate()
    public = signing.public_key()
    sig = measure("ML-DSA-44 sign", lambda: signing.sign(message))
    measure("ML-DSA-44 verify", lambda: public.verify(sig, message))
    slh = slhdsa.KeyPair.gen(slhdsa.sha2_128f)
    sig = measure("SLH-DSA-SHA2-128f sign", lambda: slh.sign_pure(message))
    assert measure("SLH-DSA-SHA2-128f verify", lambda: slh.verify_pure(message, sig))

    kem = mlkem.MLKEM768PrivateKey.generate()
    recipient = kem.public_key()
    shared, ciphertext = measure("ML-KEM-768 encapsulate", recipient.encapsulate)
    assert measure("ML-KEM-768 decapsulate", lambda: kem.decapsulate(ciphertext)) == shared
    print(json.dumps({
        "platform": platform.platform(), "python": platform.python_version(),
        "versions": {p: version(p) for p in ("numpy", "cryptography", "slh-dsa")},
        "message_bytes": len(message), "native_kem": None, "results": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
