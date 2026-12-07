"""Actual executable conformance/negative controls, not a security proof."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from wavelock.curvature_capacity_v1 import spec
from wavelock.native_crypto import integration, ots, symmetric
from wavelock.native_crypto_v1 import analysis, protocol, mlkem_control


@pytest.mark.parametrize("seed", [0, 1, 20261207])
def test_two_query_hidden_shift_recovery(seed):
    rng = np.random.default_rng(seed)
    secret = rng.integers(0, spec.P, size=(spec.N, spec.N))
    calls = []
    def oracle(query):
        calls.append(query)
        return analysis.shifted_public_map(secret, query)
    recovered = analysis.recover_hidden_shift(oracle)
    assert len(calls) == 2
    assert np.array_equal(recovered, secret)


def test_counting_merger_and_generic_targets():
    n = analysis.first_counting_merger_length()
    assert n == 1984
    states = spec.P ** (2 * spec.N_CELLS)
    assert 256 ** (n - 1) <= states < 256 ** n
    assert analysis.generic_query_targets(256)["quantum_collision"] == 256 / 3


def test_wire_canonical_and_malformed():
    e = symmetric.Envelope(symmetric.VERSION, bytes(24), b"abc", bytes(32))
    signed = integration.SignedEnvelope(e, bytes(ots.SIGNATURE_BYTES))
    wire = protocol.encode(signed)
    assert protocol.decode(wire) == signed
    assert protocol.encode(protocol.decode(wire)) == wire
    for bad in (wire[:-1], wire + b"x", b"x" + wire[1:],
                protocol.MAGIC + (4097).to_bytes(4, "big") + wire[len(protocol.MAGIC) + 4:]):
        with pytest.raises(ValueError):
            protocol.decode(bad)
    with pytest.raises(ValueError):
        protocol.encode(replace(signed, envelope=replace(e, version=b"bad")))


def test_durable_claim_and_concurrency(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with pytest.raises(Exception):
        protocol.ReplayLedger(path)
    protocol.ReplayLedger.create(path)
    public = bytes(ots.PUBLIC_BYTES)
    def claim(_):
        ledger = protocol.ReplayLedger(path)
        try:
            ledger._claim(public)
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert sum(executor.map(claim, range(4))) == 1
    with pytest.raises(ValueError, match="already accepted"):
        protocol.ReplayLedger(path)._claim(public)
    with pytest.raises(FileExistsError):
        protocol.ReplayLedger.create(path)


def test_authenticated_acceptance(tmp_path):
    key = bytes(32)
    signer = ots.NativeSigningKey()
    signed = integration.create_signed_envelope(key, signer, b"payload", b"context")
    wire = protocol.encode(signed)
    path = tmp_path / "ledger.sqlite3"
    ledger = protocol.ReplayLedger.create(path)
    with pytest.raises(ValueError):
        ledger.accept(key, signer.public_key, wire, b"wrong")
    assert ledger.accept(key, signer.public_key, wire, b"context") == b"payload"
    with pytest.raises(ValueError, match="already accepted"):
        protocol.ReplayLedger(path).accept(key, signer.public_key, wire, b"context")


def test_mlkem_external_control():
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mlkem")
    private, public = mlkem_control.generate()
    shared, ciphertext = mlkem_control.encapsulate(public)
    assert len(shared) == 32 and len(ciphertext) == 1088 and len(public) == 1184
    assert mlkem_control.decapsulate(private, ciphertext) == shared
    other, _ = mlkem_control.generate()
    assert mlkem_control.decapsulate(other, ciphertext) != shared
    damaged = bytes([ciphertext[0] ^ 1]) + ciphertext[1:]
    assert mlkem_control.decapsulate(private, damaged) != shared
    with pytest.raises(ValueError):
        mlkem_control.decapsulate(private, ciphertext[:-1])


def test_digest384_and_keyed_domains():
    from wavelock.curvature_capacity_v1 import reference
    from wavelock.native_crypto.core import frame
    from wavelock.native_crypto_v1.hash_research import hash384, keyed_expand
    state, clock = reference.absorb(frame(b"v1-hash384", b"WaveLock"))
    actual = hash384(b"WaveLock")
    assert actual == reference.squeeze(state, clock, 384)
    assert actual.hex() == ("b337d6723425a6fc88945c2244126d9a03063f8d9b6089f8a9"
                            "ea1231e4f6f4a8a4f7eb85d1a41a558a96aa6500354258")
    key = bytes(range(32))
    expected = keyed_expand(key, b"test", b"context")
    assert expected.hex() == "88a6a4a561c10faa774ba0e868f8c67e542c000780a8cefa3deb1dca0441cb99"
    assert expected != keyed_expand(key, b"other", b"context")
    assert expected != keyed_expand(key, b"test", b"other")
    assert expected != keyed_expand(key, b"test", b"context", 64)[:32]
    with pytest.raises(ValueError):
        keyed_expand(key, b"", b"context")
