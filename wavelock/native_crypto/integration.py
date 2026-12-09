"""Native pre-shared-key signed envelope; deliberately NOT public-key encryption."""
from dataclasses import dataclass

from .core import _expand
from .symmetric import Envelope, seal, open_sealed, _validate_envelope
from .ots import NativeSigningKey, verify


@dataclass(frozen=True)
class SignedEnvelope:
    envelope: Envelope
    signature: bytes


def _transcript(envelope: Envelope, aad: bytes) -> bytes:
    # Digest bounded canonical fields before passing them to the OTS.
    return _expand(b"signed-envelope", (envelope.version, envelope.nonce,
                                      envelope.ciphertext, envelope.tag, aad), 32)


def create_signed_envelope(key: bytes, signing_key: NativeSigningKey,
                           message: bytes, aad: bytes = b"") -> SignedEnvelope:
    envelope = seal(key, message, aad)
    return SignedEnvelope(envelope, signing_key.sign(_transcript(envelope, aad)))


def open_signed_envelope(key: bytes, trusted_public_key: bytes,
                         signed: SignedEnvelope, aad: bytes = b"") -> bytes:
    if type(signed) is not SignedEnvelope:
        raise ValueError("invalid signed envelope")
    _validate_envelope(signed.envelope, aad)
    if not verify(trusted_public_key, _transcript(signed.envelope, aad), signed.signature):
        raise ValueError("signature rejected")
    return open_sealed(key, signed.envelope, aad)
