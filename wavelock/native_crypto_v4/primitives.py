"""Candidate D XOF/KDF and synthetic-IV candidate, separate v4 domains."""
from secrets import token_bytes
from hmac import compare_digest
from wavelock.native_crypto.core import _key, MAX_OUTPUT
from wavelock.native_crypto_v3.batch import expand_batch
from wavelock.native_crypto_v2.siv import Envelope, _validate

VERSION = b"WL-NATIVE-D-SIV-v4"


def expand(domain, fields, length):
    return expand_batch(domain, [tuple(fields)], length, candidate="d")[0]


def xof(message, length):
    return expand(b"v4-d-xof", (message,), length)


def kdf(key, purpose, context, length=32):
    _key(key)
    if not isinstance(purpose, bytes) or not 1 <= len(purpose) <= 64:
        raise ValueError("invalid purpose")
    if type(length) is not int or not 1 <= length <= MAX_OUTPUT:
        raise ValueError("invalid output length")
    return expand(b"v4-d-kdf", (key, purpose, context, length.to_bytes(4, "big")), length)


def _keys(key):
    return kdf(key, b"tag", VERSION), kdf(key, b"stream", VERSION)


def _tag(key, nonce, aad, plaintext):
    return expand(b"v4-d-siv-tag", (key, VERSION, nonce, aad, plaintext), 32)


def _crypt(key, nonce, tag, data):
    stream = expand(b"v4-d-siv-stream", (key, VERSION, nonce, tag), len(data))
    return bytes(a ^ b for a, b in zip(data, stream))


def seal_with_nonce(key, nonce, plaintext, aad=b""):
    _validate(nonce, plaintext, aad)
    mac, enc = _keys(key)
    tag = _tag(mac, nonce, aad, plaintext)
    return Envelope(nonce, _crypt(enc, nonce, tag, plaintext), tag)


def seal(key, plaintext, aad=b""):
    return seal_with_nonce(key, token_bytes(24), plaintext, aad)


def open_sealed(key, envelope, aad=b""):
    if type(envelope) is not Envelope:
        raise ValueError("invalid envelope")
    _validate(envelope.nonce, envelope.ciphertext, aad)
    if not isinstance(envelope.tag, bytes) or len(envelope.tag) != 32:
        raise ValueError("invalid tag")
    mac, enc = _keys(key)
    plaintext = _crypt(enc, envelope.nonce, envelope.tag, envelope.ciphertext)
    if not compare_digest(envelope.tag, _tag(mac, envelope.nonce, aad, plaintext)):
        raise ValueError("authentication failed")
    return plaintext
