"""Separate 384-bit digest experiment, not a 128-bit security guarantee."""
from wavelock.native_crypto.core import _expand, _key

HASH_BYTES = 48


def hash384(message: bytes) -> bytes:
    """384 output bits for the ideal-model 128-bit quantum collision target.

    The underlying map is unchanged; structural attacks can be much cheaper.
    Domain differs from v0 hash/XOF. Existing vectors are unchanged.
    """
    return _expand(b"v1-hash384", (message,), HASH_BYTES)


def keyed_expand(key: bytes, purpose: bytes, context: bytes, length: int = 32) -> bytes:
    """Explicit purpose and context binding; unproved PRF, not an extractor."""
    _key(key)
    if not isinstance(purpose, bytes) or not 1 <= len(purpose) <= 64:
        raise ValueError("invalid purpose")
    if type(length) is not int or not 1 <= length <= 4096:
        raise ValueError("invalid output length")
    return _expand(b"v1-keyed-expand", (key, purpose, context, length.to_bytes(4, "big")), length)
