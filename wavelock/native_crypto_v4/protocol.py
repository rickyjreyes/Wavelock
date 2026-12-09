"""Context-bound signed v4 envelopes and tree-separated compact signer.

Compact chains still use Candidate B; seed separation uses Candidate D.
The intact local ledger is required; neither rollback nor distributed
single-use is guaranteed. The tree ID must be unique for each new tree.
"""
from dataclasses import dataclass
from wavelock.native_crypto.core import frame
from wavelock.native_crypto_v3 import compact
from wavelock.native_crypto_v2.siv import Envelope, _validate
from . import primitives

MAGIC = b"WL-COMPACT-SIV-v4\0"
PURPOSE = b"v4-context-siv"


def _context(context):
    if not isinstance(context, bytes) or len(context) > 4096:
        raise ValueError("invalid context")
    return context


def tree_seed(seed, tree_id, height, context):
    compact._height(height)
    if not isinstance(tree_id, bytes) or len(tree_id) != 32:
        raise ValueError("tree ID must be 32 bytes")
    return primitives.kdf(seed, b"compact-tree",
                          frame(b"v4-tree", tree_id, bytes([height]), _context(context)))


class Signer:
    def __init__(self, seed, tree_id, height, context, path, create=False):
        self.context = _context(context)
        self._inner = compact.Signer(tree_seed(seed, tree_id, height, context),
                                     height, path, create=create)
        self.root = self._inner.root
        self.height = self._inner.height

    def __reduce_ex__(self, protocol):
        raise TypeError("cannot serialize signer")


@dataclass(frozen=True)
class Signed:
    envelope: Envelope
    height: int
    signature: compact.Signature


def transcript(envelope, aad, context):
    _validate(envelope.nonce, envelope.ciphertext, aad)
    if not isinstance(envelope.tag, bytes) or len(envelope.tag) != 32:
        raise ValueError("invalid tag")
    return primitives.expand(b"v4-signed-context", (
        primitives.VERSION, _context(context), envelope.nonce,
        envelope.ciphertext, envelope.tag, aad), 48)


def seal(key, signer, message, aad=b""):
    envelope = primitives.seal(key, message, aad)
    signature = signer._inner.sign(transcript(envelope, aad, signer.context), PURPOSE)
    return Signed(envelope, signer.height, signature)


def encode(signed):
    e = signed.envelope
    _validate(e.nonce, e.ciphertext, b"")
    if not isinstance(e.tag, bytes) or len(e.tag) != 32:
        raise ValueError("invalid tag")
    return (MAGIC + len(e.ciphertext).to_bytes(4, "big") + e.nonce +
            e.ciphertext + e.tag + compact.encode(signed.height, signed.signature))


def decode(wire):
    p = len(MAGIC)
    if not isinstance(wire, bytes) or not wire.startswith(MAGIC) or len(wire) < p + 60:
        raise ValueError("invalid wire")
    n = int.from_bytes(wire[p:p+4], "big")
    p += 4
    if n > 4096 or len(wire) < p + 56 + n:
        raise ValueError("invalid ciphertext length")
    e = Envelope(wire[p:p+24], wire[p+24:p+24+n], wire[p+24+n:p+56+n])
    h, sig = compact.decode(wire[p+56+n:])
    return Signed(e, h, sig)


def open_sealed(key, receiver, wire, aad=b""):
    signed = decode(wire)
    anchor = receiver.current()
    root, height, context = anchor
    if signed.height != height or not compact.verify(
        root, height, transcript(signed.envelope, aad, context), signed.signature, PURPOSE
    ):
        raise ValueError("signature or context rejected")
    plaintext = primitives.open_sealed(key, signed.envelope, aad)
    # Commit the exact root/context snapshot that was verified.
    receiver._commit(anchor, signed.signature)
    return plaintext
