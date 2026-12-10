"""Research encrypt-then-tag construction. Not a validated AEAD."""
from dataclasses import dataclass
from hmac import compare_digest
from secrets import token_bytes

from .core import _expand, _key, native_kdf, MAX_OUTPUT

VERSION = b"WL-NATIVE-ETM-v0"
NONCE_BYTES = 24
TAG_BYTES = 32


@dataclass(frozen=True)
class Envelope:
    version: bytes
    nonce: bytes
    ciphertext: bytes
    tag: bytes


def _nonce(nonce: bytes) -> None:
    if not isinstance(nonce, bytes) or len(nonce) != NONCE_BYTES:
        raise ValueError("invalid nonce")


def _inputs(data: bytes, aad: bytes) -> None:
    if not isinstance(data, bytes) or len(data) > MAX_OUTPUT:
        raise ValueError("payload must be bytes, at most 4096 bytes")
    if not isinstance(aad, bytes) or len(aad) > MAX_OUTPUT:
        raise ValueError("invalid associated data")


def _keys(key: bytes) -> tuple:
    _key(key)
    return native_kdf(key, b"etm-encryption"), native_kdf(key, b"etm-authentication")


def _xor(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def _tag(mac_key: bytes, nonce: bytes, ciphertext: bytes, aad: bytes) -> bytes:
    return _expand(b"etm-tag", (mac_key, VERSION, nonce, aad, ciphertext), TAG_BYTES)


def seal(key: bytes, plaintext: bytes, aad: bytes = b"") -> Envelope:
    """Fresh OS-generated nonce on every call; no caller nonce override."""
    _inputs(plaintext, aad)
    enc_key, mac_key = _keys(key)
    nonce = token_bytes(NONCE_BYTES)
    stream = _expand(b"etm-stream", (enc_key, VERSION, nonce), len(plaintext))
    ciphertext = _xor(plaintext, stream)
    return Envelope(VERSION, nonce, ciphertext, _tag(mac_key, nonce, ciphertext, aad))


def _validate_envelope(envelope: Envelope, aad: bytes) -> None:
    if type(envelope) is not Envelope or type(envelope.version) is not bytes or envelope.version != VERSION:
        raise ValueError("invalid native envelope version")
    _nonce(envelope.nonce)
    _inputs(envelope.ciphertext, aad)
    if not isinstance(envelope.tag, bytes) or len(envelope.tag) != TAG_BYTES:
        raise ValueError("invalid tag")


def open_sealed(key: bytes, envelope: Envelope, aad: bytes = b"") -> bytes:
    _validate_envelope(envelope, aad)
    enc_key, mac_key = _keys(key)
    expected = _tag(mac_key, envelope.nonce, envelope.ciphertext, aad)
    if not compare_digest(expected, envelope.tag):
        raise ValueError("authentication failed")
    stream = _expand(b"etm-stream", (enc_key, VERSION, envelope.nonce),
                     len(envelope.ciphertext))
    return _xor(envelope.ciphertext, stream)
