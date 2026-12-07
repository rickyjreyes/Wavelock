"""Research signed SIV envelope: shared key only, no native KEM."""
from dataclasses import dataclass
from wavelock.native_crypto.core import _expand
from . import siv, merkle

MAGIC=b"WL-SIGNED-SIV-v2\x00"


@dataclass(frozen=True)
class SignedEnvelope:
    envelope: siv.Envelope
    signature: merkle.Signature
    height: int


def _transcript(e,aad):
    return _expand(b"v2-signed-siv",(siv.VERSION,e.nonce,e.ciphertext,e.tag,aad),48)


def seal(key,signer,message,aad=b""):
    e=siv.seal(key,message,aad)
    return SignedEnvelope(e,signer.sign(_transcript(e,aad)),signer.height)


def encode(signed):
    e=signed.envelope
    siv._validate(e.nonce,e.ciphertext,b"")
    if not isinstance(e.tag,bytes) or len(e.tag)!=32:
        raise ValueError("invalid tag")
    return (MAGIC+len(e.ciphertext).to_bytes(4,"big")+e.nonce+e.ciphertext+e.tag+
            merkle.encode_signature(signed.height,signed.signature))


def decode(wire):
    p=len(MAGIC)
    if not isinstance(wire,bytes) or not wire.startswith(MAGIC) or len(wire)<p+4+24+32:
        raise ValueError("invalid signed envelope")
    n=int.from_bytes(wire[p:p+4],"big"); p+=4
    if n>4096 or len(wire)<p+24+n+32:
        raise ValueError("invalid ciphertext length")
    nonce=wire[p:p+24]; p+=24
    ciphertext=wire[p:p+n]; p+=n
    tag=wire[p:p+32]; p+=32
    height,sig=merkle.decode_signature(wire[p:])
    return SignedEnvelope(siv.Envelope(nonce,ciphertext,tag),sig,height)


def open_sealed(key,root,height,ledger,wire,aad=b""):
    signed=decode(wire)
    if signed.height!=height:
        raise ValueError("unexpected signature height")
    # AAD / ciphertext / tag authenticate before replay state is consumed.
    plaintext=siv.open_sealed(key,signed.envelope,aad)
    ledger.accept(root,height,_transcript(signed.envelope,aad),signed.signature)
    return plaintext
