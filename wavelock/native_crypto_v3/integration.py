"""Versioned compact-signed SIV research protocol, pre-shared keys only."""
from dataclasses import dataclass
from wavelock.native_crypto.core import _expand
from wavelock.native_crypto_v2 import siv
from . import compact

MAGIC=b"WL-COMPACT-SIV-v3\0"


@dataclass(frozen=True)
class Signed:
    envelope: siv.Envelope
    height: int
    signature: compact.Signature


def _transcript(e,aad):
    return _expand(b"v3-compact-siv",(siv.VERSION,e.nonce,e.ciphertext,e.tag,aad),48)


def seal(key,signer,message,aad=b""):
    e=siv.seal(key,message,aad)
    return Signed(e,signer.height,signer.sign(_transcript(e,aad),purpose=b"siv-envelope"))


def encode(signed):
    e=signed.envelope
    siv._validate(e.nonce,e.ciphertext,b"")
    if not isinstance(e.tag,bytes) or len(e.tag)!=32:
        raise ValueError("invalid tag")
    return MAGIC+len(e.ciphertext).to_bytes(4,"big")+e.nonce+e.ciphertext+e.tag+compact.encode(signed.height,signed.signature)


def decode(wire):
    p=len(MAGIC)
    if not isinstance(wire,bytes) or not wire.startswith(MAGIC) or len(wire)<p+4+24+32:
        raise ValueError("invalid wire")
    n=int.from_bytes(wire[p:p+4],"big"); p+=4
    if n>4096 or len(wire)<p+24+n+32:
        raise ValueError("invalid ciphertext length")
    nonce=wire[p:p+24]; p+=24
    data=wire[p:p+n]; p+=n
    tag=wire[p:p+32]; p+=32
    h,sig=compact.decode(wire[p:])
    return Signed(siv.Envelope(nonce,data,tag),h,sig)


def open_sealed(key,receiver,wire,aad=b""):
    signed=decode(wire)
    plaintext=siv.open_sealed(key,signed.envelope,aad)
    receiver.accept(_transcript(signed.envelope,aad),signed.signature,purpose=b"siv-envelope",expected_height=signed.height)
    return plaintext
