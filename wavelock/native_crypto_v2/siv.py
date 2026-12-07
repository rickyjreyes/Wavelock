"""Research synthetic-IV encryption, unproved native PRF assumptions.

Nonce repetition does not mechanically repeat a stream for different tags.
Equality leakage and all underlying native-map security risks remain.
"""
from dataclasses import dataclass
from hmac import compare_digest
from secrets import token_bytes
from wavelock.native_crypto.core import _expand, _key, MAX_OUTPUT
from wavelock.native_crypto_v1.hash_research import keyed_expand

VERSION = b"WL-NATIVE-SIV-v2"
NONCE_BYTES = 24
TAG_BYTES = 32


@dataclass(frozen=True)
class Envelope:
    nonce: bytes
    ciphertext: bytes
    tag: bytes


def _validate(nonce, data, aad):
    if not isinstance(nonce, bytes) or len(nonce)!=NONCE_BYTES:
        raise ValueError("invalid nonce")
    if any(not isinstance(x,bytes) or len(x)>MAX_OUTPUT for x in (data,aad)):
        raise ValueError("invalid payload or associated data")


def _keys(key):
    _key(key)
    return (keyed_expand(key,b"v2-siv-tag",VERSION),
            keyed_expand(key,b"v2-siv-stream",VERSION))


def _tag(mac,nonce,plaintext,aad):
    return _expand(b"v2-siv-tag",(mac,VERSION,nonce,aad,plaintext),TAG_BYTES)


def _xor_stream(enc,nonce,tag,data):
    stream=_expand(b"v2-siv-stream",(enc,VERSION,nonce,tag),len(data))
    return bytes(x^y for x,y in zip(data,stream))


def _seal_with_nonce(key,nonce,plaintext,aad=b""):
    """Explicit nonce hook for deterministic tests; normal callers use seal."""
    _validate(nonce,plaintext,aad)
    mac,enc=_keys(key)
    tag=_tag(mac,nonce,plaintext,aad)
    return Envelope(nonce,_xor_stream(enc,nonce,tag,plaintext),tag)


def seal(key,plaintext,aad=b""):
    return _seal_with_nonce(key,token_bytes(NONCE_BYTES),plaintext,aad)


def open_sealed(key,envelope,aad=b""):
    if type(envelope) is not Envelope:
        raise ValueError("invalid envelope")
    _validate(envelope.nonce,envelope.ciphertext,aad)
    if not isinstance(envelope.tag,bytes) or len(envelope.tag)!=TAG_BYTES:
        raise ValueError("invalid tag")
    mac,enc=_keys(key)
    plaintext=_xor_stream(enc,envelope.nonce,envelope.tag,envelope.ciphertext)
    if not compare_digest(envelope.tag,_tag(mac,envelope.nonce,plaintext,aad)):
        raise ValueError("authentication failed")
    return plaintext
