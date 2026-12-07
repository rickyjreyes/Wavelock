"""Byte-exact experiment over the frozen CC-Core-v1-B absorb/squeeze map."""
from wavelock.curvature_capacity_v1.optimized import absorb, squeeze

VERSION = b"WaveLock-Native-Research-v0"
MAX_FIELD = 8192
MAX_OUTPUT = 4096
KEY_BYTES = 32


def frame(domain: bytes, *fields: bytes) -> bytes:
    """Unambiguous version, domain, count and length-prefixed fields."""
    if not isinstance(domain, bytes) or not 1 <= len(domain) <= 64:
        raise ValueError("domain must be 1..64 bytes")
    if len(fields) > 16:
        raise ValueError("too many fields")
    result = VERSION + b"\x00" + bytes([len(domain)]) + domain + bytes([len(fields)])
    for field in fields:
        if not isinstance(field, bytes) or len(field) > MAX_FIELD:
            raise ValueError("field must be bytes of bounded length")
        result += len(field).to_bytes(4, "big") + field
    return result


def _expand(domain: bytes, fields: tuple, length: int) -> bytes:
    if type(length) is not int or not 0 <= length <= MAX_OUTPUT:
        raise ValueError("invalid output length")
    msg = frame(domain, *fields)
    if not length:
        return b""
    psi, acc, clock = absorb(msg)
    return squeeze(psi, acc, clock, 8 * length)


def native_hash(message: bytes) -> bytes:
    return _expand(b"hash", (message,), 32)


def native_xof(message: bytes, length: int) -> bytes:
    """Prefix-consistent direct squeeze, distinct from the hash domain."""
    return _expand(b"xof", (message,), length)


def _key(key: bytes) -> None:
    if not isinstance(key, bytes) or len(key) != KEY_BYTES:
        raise ValueError("exactly 32 key bytes required")


def native_kdf(key: bytes, context: bytes, length: int = 32) -> bytes:
    """Experimental keyed expansion only; not a password KDF/extractor."""
    _key(key)
    if type(length) is not int or not 1 <= length <= MAX_OUTPUT:
        raise ValueError("invalid KDF length")
    return _expand(b"kdf", (key, context, length.to_bytes(4, "big")), length)
