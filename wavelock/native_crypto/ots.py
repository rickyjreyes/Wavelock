"""Native-hash Lamport OTS research candidate; single process, single use."""
from hmac import compare_digest
from os import getpid
from secrets import token_bytes
from threading import Lock

from .core import _expand, MAX_FIELD

N_BITS = 256
SLICE_BYTES = 32
PUBLIC_BYTES = N_BITS * 2 * SLICE_BYTES
SIGNATURE_BYTES = N_BITS * SLICE_BYTES


def _digest(public: bytes, message: bytes) -> bytes:
    # Public key may exceed the generic per-field limit; bind two ordered halves.
    return _expand(b"ots-message", (public[:PUBLIC_BYTES // 2],
                                  public[PUBLIC_BYTES // 2:], message), 32)


def _indices(digest: bytes):
    for i in range(N_BITS):
        yield 2 * i + ((digest[i // 8] >> (7 - i % 8)) & 1)


def _commit(index: int, secret: bytes) -> bytes:
    return _expand(b"ots-commit", (index.to_bytes(2, "big"), secret), SLICE_BYTES)


class NativeSigningKey:
    """Non-exportable API object; not durable, not a hardware secret store."""

    def __init__(self):
        self._owner_pid = getpid()
        self._lock = Lock()
        self._secrets = tuple(token_bytes(SLICE_BYTES) for _ in range(N_BITS * 2))
        self._public = b"".join(_commit(i, x) for i, x in enumerate(self._secrets))

    @property
    def public_key(self) -> bytes:
        return self._public

    def sign(self, message: bytes) -> bytes:
        if not isinstance(message, bytes) or len(message) > MAX_FIELD:
            raise ValueError("invalid message")
        if getpid() != self._owner_pid:
            raise ValueError("one-time key cannot be used after fork")
        with self._lock:
            if self._secrets is None:
                raise ValueError("one-time signing key consumed")
            secrets = self._secrets
            self._secrets = None  # consume before any signature is returned
            return b"".join(secrets[i] for i in _indices(_digest(self._public, message)))

    def __reduce_ex__(self, protocol):
        raise TypeError("experimental one-time key cannot be copied or serialized")


def verify(public: bytes, message: bytes, signature: bytes) -> bool:
    if (not isinstance(public, bytes) or len(public) != PUBLIC_BYTES
            or not isinstance(signature, bytes) or len(signature) != SIGNATURE_BYTES
            or not isinstance(message, bytes) or len(message) > MAX_FIELD):
        return False
    valid = True
    for j, i in enumerate(_indices(_digest(public, message))):
        secret = signature[j * SLICE_BYTES:(j + 1) * SLICE_BYTES]
        commitment = public[i * SLICE_BYTES:(i + 1) * SLICE_BYTES]
        valid &= compare_digest(_commit(i, secret), commitment)
    return valid
