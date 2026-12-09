"""Native research functional conformance; not evidence of cryptographic hardness."""
from dataclasses import replace
import copy

import pytest

from wavelock.curvature_capacity_v1 import reference
from wavelock.native_crypto import (
    native_hash, native_xof, native_kdf, seal, open_sealed,
    NativeSigningKey, verify, create_signed_envelope, open_signed_envelope,
)
from wavelock.native_crypto.core import frame
from wavelock.native_crypto import ots, symmetric


def test_vectors_reference_and_framing():
    assert native_hash(b"").hex() == (
        "108b2c11fc7e126b2fa3ec3da15ab8b93b364f4ff3d8a591e4b8a8ed93b0a057")
    expected = ("8cb4d105dd2ddfe9552af6d90a2b791fce7d588475553dea4b9767e7c446943749"
                "f101c0f4eac1448bd3414124a65d0aecda53c86391596c49820ced09831135")
    assert native_xof(b"WaveLock", 64).hex() == expected
    state, clock = reference.absorb(frame(b"xof", b"WaveLock"))
    assert reference.squeeze(state, clock, 512).hex() == expected
    assert native_xof(b"WaveLock", 23) == bytes.fromhex(expected)[:23]
    assert native_xof(b"WaveLock", 0) == b""
    assert native_hash(b"WaveLock") != native_xof(b"WaveLock", 32)
    assert frame(b"x", b"ab", b"c") != frame(b"x", b"a", b"bc")
    assert native_kdf(bytes(range(32)), b"test").hex() == (
        "5960742c548c7a966ff94e65653736b12a4002b5390f7589bc0e5b36c8366116")
    assert native_kdf(bytes(32), b"a") != native_kdf(bytes(32), b"b")


@pytest.mark.parametrize("message", [b"", b"a", bytes(range(256)), bytes(4096)])
def test_roundtrip_and_nonce(message):
    key = bytes(range(32))
    one = seal(key, message, b"context")
    two = seal(key, message, b"context")
    assert one.nonce != two.nonce
    assert open_sealed(key, one, b"context") == message
    assert open_sealed(key, two, b"context") == message


def test_reject_tampering():
    key = bytes(32)
    e = seal(key, b"secret", b"context")
    for bad in [
        replace(e, version=b"legacy"),
        replace(e, nonce=b"x" * 24),
        replace(e, ciphertext=b"secreu"),
        replace(e, tag=bytes(32)),
        replace(e, tag=e.tag[:-1]),
        replace(e, nonce=b""),
    ]:
        with pytest.raises(ValueError):
            open_sealed(key, bad, b"context")
    with pytest.raises(ValueError):
        open_sealed(key, e, b"changed")
    with pytest.raises(ValueError):
        open_sealed(b"x" * 32, e, b"context")
    with pytest.raises(ValueError):
        seal(key, bytes(4097))
    with pytest.raises(ValueError):
        native_kdf(b"short", b"ctx")
    with pytest.raises(ValueError):
        native_xof(b"x", 4097)


def test_deterministic_cipher_vector(monkeypatch):
    monkeypatch.setattr(symmetric, "token_bytes", lambda n: bytes(range(n)))
    e = seal(bytes(range(32)), b"WaveLock", b"test")
    assert e.ciphertext.hex() == "e6d029e403128f69"
    assert e.tag.hex() == "677d6a25412bdfef958a45c6d6c18cd9077532d2a6dc71a89adbbc33d194d9cc"


def test_native_signature_and_integration():
    key = bytes(range(32))
    signer = NativeSigningKey()
    public = signer.public_key
    with pytest.raises(TypeError):
        copy.copy(signer)
    signed = create_signed_envelope(key, signer, b"native payload", b"context")
    assert open_signed_envelope(key, public, signed, b"context") == b"native payload"
    with pytest.raises(ValueError):
        signer.sign(b"reuse")
    assert not verify(public[:-1], b"x", signed.signature)
    assert not verify(public, b"x", signed.signature[:-1])
    damaged = replace(signed, signature=bytes([signed.signature[0] ^ 1]) + signed.signature[1:])
    with pytest.raises(ValueError):
        open_signed_envelope(key, public, damaged, b"context")
    with pytest.raises(ValueError):
        open_signed_envelope(key, public, signed, b"changed")


def test_fork_guard(monkeypatch):
    # Isolate the guard; full key generation is exercised in the integration test.
    signer = object.__new__(NativeSigningKey)
    signer._owner_pid = 1
    monkeypatch.setattr(ots, "getpid", lambda: 2)
    with pytest.raises(ValueError, match="fork"):
        signer.sign(b"message")


@pytest.mark.parametrize("a,b", [(1, 7), (11, 5), (32, 16)])
def test_naive_orbit_kem_obstruction(a, b):
    from wavelock.native_crypto.kem_research import orbit_negative_control
    result = orbit_negative_control(a, b)
    assert result["agrees"]
    assert result["search_rounds"] <= a


@pytest.mark.parametrize("changes", [
    {"version": bytearray(symmetric.VERSION)}, {"nonce": bytes(23)},
    {"tag": bytes(31)}, {"ciphertext": bytes(4097)},
])
def test_signed_envelope_validates_before_transcript(monkeypatch, changes):
    from wavelock.native_crypto import integration

    envelope = symmetric.Envelope(symmetric.VERSION, bytes(24), b"", bytes(32))
    signed = integration.SignedEnvelope(replace(envelope, **changes), b"")
    monkeypatch.setattr(integration, "_transcript",
                        lambda *args: pytest.fail("processed an invalid envelope"))
    with pytest.raises(ValueError):
        open_signed_envelope(bytes(32), b"", signed)


@pytest.mark.parametrize("bits", [0, 1, 7, 8, 9, 63, 64, 65])
def test_squeeze_preserves_partial_byte_order(bits):
    from wavelock.curvature_capacity_v1 import optimized

    message = b"partial squeeze"
    state, clock = reference.absorb(message)
    assert optimized.squeeze(*optimized.absorb(message), bits) == reference.squeeze(state, clock, bits)
