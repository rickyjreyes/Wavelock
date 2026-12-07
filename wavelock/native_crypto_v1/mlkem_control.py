"""External standardized KEM comparison; NOT WaveLock-native or production protocol.

Optional cryptography backend; no fallback to X25519 or experimental primitives.
"""
PUBLIC_BYTES = 1184
CIPHERTEXT_BYTES = 1088
SHARED_BYTES = 32


def _backend():
    try:
        from cryptography.hazmat.primitives.asymmetric.mlkem import (
            MLKEM768PrivateKey, MLKEM768PublicKey,
        )
    except ImportError as exc:
        raise RuntimeError("ML-KEM unavailable: install a supported cryptography backend") from exc
    return MLKEM768PrivateKey, MLKEM768PublicKey


def _fixed(value, n):
    if not isinstance(value, bytes) or len(value) != n:
        raise ValueError("invalid ML-KEM field length")


def generate():
    private, _ = _backend()
    secret = private.generate()
    return secret, secret.public_key().public_bytes_raw()


def encapsulate(public: bytes):
    _fixed(public, PUBLIC_BYTES)
    _, public_cls = _backend()
    shared, ciphertext = public_cls.from_public_bytes(public).encapsulate()
    return shared, ciphertext


def decapsulate(private, ciphertext: bytes):
    _fixed(ciphertext, CIPHERTEXT_BYTES)
    private_cls, _ = _backend()
    if not isinstance(private, private_cls):
        raise ValueError("invalid ML-KEM private key")
    return private.decapsulate(ciphertext)
